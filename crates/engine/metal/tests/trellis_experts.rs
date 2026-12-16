//! Routed-expert trellis kernels on records of the trellis formats of store::FORMATS against the CPU reference decode
//! (store::TrellisMat::decode, src/codec.rs; bit-exact with the reference encoder's vectors, tests/fmt2_vectors.rs):
//! the free-first-state formats 2, 3, 5, 6 (4-, 6-, 3-, 2-bit mul1) and fmt2 records (tail-biting, per-part rates;
//! mul1 ids 64..127 and 3INST ids 192..255 with QTIP's constants and with the C5 table; extended ids 256..443 with
//! the C5 / C8 table, also with the 7 / 8-bit parts in mul1, and the 1- and 1.25-bit parts of the rate codes 10 and 11) covering every part codec in both parts. One-hot inputs
//! read every weight of a record back through the kernels:
//! bit for bit through the decode down projection (kExpB) and the prefill grouped GEMM (kPfMoeTiles + kGroupedNax2,
//! gate_up and down), through the decode gate_up (kExpA) up to the swiglu's exp. The 2-row verify kernels (kVExpA,
//! kVExpB), the merged 3-4 row ones (kVExpAN, kVExpBN) and the grouped ones of up to 16 rows (kVExpAG, kVHad + kVExpBG)
//! are bit-identical per row with the decode kernels on random inputs. The records are loaded through
//! store::load_layer_bank (one bank per part for all formats, per-expert maps, sign check).
//! Random records always (formats 2, 3, 5, 6: three per format in one synthetic layer; fmt2: two records of each of 8
//! formats in another, the same for the 3INST ids in a third and in an all-3INST store in a fourth); with MICRINF_TEST_STORE=<store dir> (a model's
//! d4p-rows4/) also real records: the layer with the most trellis formats, two experts per format.
//! Run:  cargo test --release -p micrinf-engine-metal --test trellis_experts -- --nocapture
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
mod common;

use std::{fs::File, io::Write, os::unix::fs::FileExt, path::Path};

use micrinf_engine_metal::{
    codec::{Codec, Inst3Consts, Inst3Table},
    gpu::{Arg, Buffer, Gpu, Pipeline},
    npy::{f16_to_f32, f32_to_f16},
    prefill::{
        int8::{self, PF_GROUPED_INT8, PF_ROWS_INT8},
        kernels::{build_for as pf_build_for, PF_COL_A, PF_COL_B, PF_GROUPED_NAX2, PF_MOE_TILES},
        max_tiles, TILE_ROWS,
    },
    specs::{self, i, spec},
    store::{
        check_store_json, codec_index, codecs_of, load_layer_bank, read_index, Format, IndexEntry, LayerBank,
        TrellisMat, EMAP_STRIDE,
    },
};

const H: usize = 2048;
/// grouped passes: experts with at least this many rows on the canonical NAX tiles (the others on column tiles)
const XSMIN: usize = 3;
const I: usize = 512;
const TOPK: usize = 8;
/// one-hot input value (fp16 1024: v * M exact in fp16 for every mul1 and 3INST value)
const M: f32 = 1024.0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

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
fn random_record(r: &mut Rng, format: i32, gsign: &[i8], dsign: &[i8]) -> Vec<u8> {
    let f = Format::of(format).unwrap();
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

/// The free-first-state mul1 formats of the published stores (4-, 6-, 3-, 2-bit).
const LEGACY: [i32; 4] = [2, 3, 5, 6];

/// fmt2 formats of the codebook family starting at `first` (64: mul1, 192: 3INST) covering every part codec of the
/// family in both parts: first + 8 c + (7 - c) (rates c / 7 - c).
fn fmt2_ids(first: i32) -> Vec<i32> {
    (0..8).map(|c| first + 8 * c + (7 - c)).collect()
}

/// Extended ids covering the rate codes 0..11 in both parts: 256 + 16 c + (11 - c).
fn ext_ids() -> Vec<i32> {
    (0..12).map(|c| 256 + 16 * c + (11 - c)).collect()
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

/// Every trellis format id of the format table (a real store may hold any of them).
fn trellis_ids() -> Vec<i32> {
    Format::all().filter(|f| f.codecs().is_some()).map(|f| f.id).collect()
}

/// Synthetic layer 0 in a temporary experts.bin: expert e has format ids[e % ids.len()] (`n` experts), one set of signs.
fn synthetic(gpu: &Gpu, ids: &[i32], t: &Inst3Table, n: usize) -> (LayerBank, Vec<Expert>, Vec<Codec>) {
    let mut r = Rng(5);
    let sgn = |r: &mut Rng, n: usize| (0..n).map(|_| if r.next() & 1 == 0 { 1i8 } else { -1 }).collect::<Vec<_>>();
    let (gsign, dsign) = (sgn(&mut r, 2048), sgn(&mut r, 512));
    let path = std::env::temp_dir().join(format!("micrinf-trellis-test-{}.bin", std::process::id()));
    let mut f = File::create(&path).unwrap();
    let (mut index, mut experts, mut off) = (Vec::new(), Vec::new(), 0u64);
    for e in 0..n {
        let format = ids[e % ids.len()];
        let rec = random_record(&mut r, format, &gsign, &dsign);
        let size = rec.len() as u64;
        f.write_all(&rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push(IndexEntry { layer: 0, expert: e as i32, format, offset: off, size });
        experts.push(Expert::new(e, format, t, &rec));
        off += size + pad;
    }
    drop(f);
    let bank = load_layer_bank(gpu, &index, t, &File::open(&path).unwrap(), 0).unwrap();
    std::fs::remove_file(&path).unwrap();
    (bank, experts, codecs_of(&index, t))
}

/// The layer of a real store with the most trellis formats (first such layer), two experts per format.
fn real(gpu: &Gpu, dir: &Path) -> (LayerBank, Vec<Expert>, Vec<Codec>) {
    let index = read_index(&dir.join("index.npy")).unwrap();
    let t = check_store_json(&std::fs::read(dir.join("store.json")).unwrap(), &index).unwrap();
    let bin = File::open(dir.join("experts.bin")).unwrap();
    let nfmt = |l: i32| trellis_ids().iter().filter(|&&f| index.iter().any(|e| e.layer == l && e.format == f)).count();
    let layer = (0..=index.iter().map(|e| e.layer).max().unwrap()).max_by_key(|&l| (nfmt(l), -l)).unwrap();
    let mut experts = Vec::new();
    for f in trellis_ids() {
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
    let counts: Vec<String> = trellis_ids()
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
    vexp_n: [(Pipeline, Pipeline); 2],
    /// verify passes grouped by expert: (rows, kVExpAG, kVExpBG), and kVHad
    vexp_g: Vec<(usize, Pipeline, Pipeline)>,
    /// grouped verify passes (expert tiles): (R, kXGroup) and gather A, gather B, kXColA, kXColB
    xg: Vec<(usize, Pipeline)>,
    xt: [Pipeline; 4],
    /// A1 canonical NAX tiles (kXCanA / kXCanB) and kXGroup (SMIN 1, CAP 16) of R rows
    xcan: [Pipeline; 2],
    /// kExpAW / kExpBW with MW = 2 / 4 rows per lane (XDIV 8)
    exp_aw: Vec<(usize, Pipeline)>,
    exp_bw: Vec<(usize, Pipeline)>,
    xcg: Vec<(usize, Pipeline)>,
    had: Pipeline,
    tiles: Pipeline,
    /// kGroupedNax2 gate_up and down, one instance per part codec
    nax: [Vec<Pipeline>; 2],
    /// prefill column tiles (MINR past any expert's rows: every tile), (gate_up, down) with FAST 0 / 1
    col: Vec<(Pipeline, Pipeline)>,
    rows: usize,
    /// the routed experts in the A1 canonical order (store::a1_experts when built): the NAX twins are checked
    canon: bool,
    nt: usize,
}

impl Kernels {
    /// The kernels for the part codecs `codecs` (a store's: its 3INST constants are compile-time).
    fn new(gpu: &Gpu, tokens: usize, codecs: &[Codec]) -> Kernels {
        let exp_a = |xdiv| spec("kExpA").instance(&[("RP", i(1)), ("XDIV", i(xdiv))], &[]);
        let insts = vec![
            exp_a(1),
            exp_a(8),
            spec("kExpB").instance(&[("RB", i(1))], &[]),
            spec("kVExpA").instance(&[("RP", i(1))], &[]),
            spec("kVExpB").instance(&[("RB", i(1))], &[]),
            spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(3))], &[]),
            spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(3))], &[]),
            spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(4))], &[]),
            spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(4))], &[]),
        ];
        let [exp_a1, exp_a8, exp_b, vexp_a, vexp_b, an3, bn3, an4, bn4] =
            specs::build_for(gpu, &insts, codecs).unwrap().try_into().ok().unwrap();
        let gr = [3usize, 5, 8, 16];
        let mut insts = vec![spec("kVHad").instance(&[], &[])];
        for &r in &gr {
            let t = |n: &'static str| vec![(n, i(1)), ("R", i(r as i64))];
            insts.push(spec("kVExpAG").instance(&t("RP"), &[]));
            insts.push(spec("kVExpBG").instance(&t("RB"), &[]));
        }
        let mut ps = specs::build_for(gpu, &insts, codecs).unwrap().into_iter();
        let had = ps.next().unwrap();
        let vexp_g = gr.iter().map(|&r| (r, ps.next().unwrap(), ps.next().unwrap())).collect();
        let xr = [6usize, 16, 64];
        let mut insts = vec![
            spec("kXGather").instance(&[("W", i(H as i64)), ("DIV", i(8))], &[]),
            spec("kXGather").instance(&[("W", i(I as i64)), ("DIV", i(1))], &[]),
            spec("kXColA").instance(&[("RP", i(1))], &[]),
            spec("kXColB").instance(&[("RB", i(1))], &[]),
        ];
        insts.extend(
            xr.iter().map(|&r| {
                spec("kXGroup").instance(&[("R", i(r as i64)), ("SMIN", i(XSMIN as i64)), ("CAP", i(16))], &[])
            }),
        );
        let mut ps = specs::build_for(gpu, &insts, codecs).unwrap().into_iter();
        let xt: [Pipeline; 4] = std::array::from_fn(|_| ps.next().unwrap());
        let xg = xr.iter().map(|&r| (r, ps.next().unwrap())).collect();
        let cr = [1usize, 2, 3, 8, 16];
        let mut insts = vec![spec("kXCanA").instance(&[], &[]), spec("kXCanB").instance(&[], &[])];
        insts.extend(
            cr.iter().map(|&r| spec("kXGroup").instance(&[("R", i(r as i64)), ("SMIN", i(1)), ("CAP", i(16))], &[])),
        );
        let mut ps = specs::build_for(gpu, &insts, codecs).unwrap().into_iter();
        let xcan: [Pipeline; 2] = std::array::from_fn(|_| ps.next().unwrap());
        let mws = [2usize, 4];
        let insts: Vec<_> =
            mws.iter().map(|&m| spec("kExpAW").instance(&[("MW", i(m as i64)), ("XDIV", i(8))], &[])).collect();
        let exp_aw = mws.iter().copied().zip(specs::build_for(gpu, &insts, codecs).unwrap()).collect();
        let insts: Vec<_> = mws.iter().map(|&m| spec("kExpBW").instance(&[("MW", i(m as i64))], &[])).collect();
        let exp_bw = mws.iter().copied().zip(specs::build_for(gpu, &insts, codecs).unwrap()).collect();
        let xcg = cr.iter().map(|&r| (r, ps.next().unwrap())).collect();
        let nt = max_tiles(tokens);
        let ts = TILE_ROWS as i64;
        let insts = vec![
            PF_MOE_TILES.instance(&[TOPK as i64, nt as i64, ts]),
            PF_COL_A.instance(&[1 << 20, 0]),
            PF_COL_B.instance(&[1 << 20, 0]),
            PF_COL_A.instance(&[1 << 20, 1]),
            PF_COL_B.instance(&[1 << 20, 1]),
        ];
        let [tiles, ca0, cb0, ca1, cb1] = pf_build_for(gpu, &insts, codecs).unwrap().try_into().ok().unwrap();
        let col = vec![(ca0, cb0), (ca1, cb1)];
        Kernels {
            exp_a1,
            exp_a8,
            exp_b,
            vexp_a,
            vexp_b,
            vexp_n: [(an3, bn3), (an4, bn4)],
            vexp_g,
            xg,
            xcan,
            exp_aw,
            exp_bw,
            xcg,
            xt,
            had,
            tiles,
            nax: nax_pipes(gpu, codecs),
            col,
            rows: tokens * TOPK,
            canon: micrinf_engine_metal::store::a1_experts(),
            nt,
        }
    }
}

/// kGroupedNax2 gate_up and down as the prefill builds them: one instance per part codec, each for its codec's tiles.
fn nax_pipes(gpu: &Gpu, codecs: &[Codec]) -> [Vec<Pipeline>; 2] {
    [(H, 2 * I, 1), (I, H, 0)].map(|(c, r, xind)| {
        let t = |f| [c as i64, r as i64, TILE_ROWS as i64, 128, 64, 8, 1, xind, 0, f];
        let insts: Vec<_> = codecs.iter().map(|&c| PF_GROUPED_NAX2.instance(&t(codec_index(c) as i64))).collect();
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
    if !micrinf_engine_metal::store::a1_experts() {
        return; // (the prefill's tiles are the same in both decode orders: once is enough)
    }
    let (c, r) = if gate { (H, 2 * I) } else { (I, H) };
    let coarse: Vec<Codec> = codecs.iter().copied().filter(|&c| int8::fits(c)).collect();
    let mut insts: Vec<_> = coarse.iter().map(|&c| PF_GROUPED_INT8.instance(&int8::targs(gate, c))).collect();
    insts.push(PF_ROWS_INT8.instance(&[c as i64]));
    let pipes = pf_build_for(gpu, &insts, codecs).unwrap();
    let n = x.len() / (2 * c);
    let (q, ts, out) = (gpu.buffer(n * c).unwrap(), gpu.buffer(n * 4).unwrap(), gpu.buffer(y.len() * 2).unwrap());
    let grid = [c / 8, n, 1];
    gpu.run(|e| e.dispatch(pipes.last().unwrap(), &[x, &q, &ts].map(Arg::from), grid, [c / 8, 1, 1])).unwrap();
    let tail = [tl[0], tl[1], &ts, &out].map(Arg::from);
    let args = [&[Arg::from(&q)], &bank_args(bk, gate)[..], &tail].concat();
    pipes[..coarse.len()].iter().for_each(|p| run(gpu, p, &args, [(r / 128) * 256, nt, 1]));
    let out = out.to_vec::<u16>();
    for (t, (codec, scale)) in rows.iter().enumerate().filter(|(_, r)| int8::fits(r.0)) {
        let step = int8::peak(*codec) / 126.;
        for j in 0..r {
            let (a, b) = (f16_to_f32(out[t * r + j]), f16_to_f32(y[t * r + j]));
            assert!(
                (a - b).abs() <= 0.51 * step * M * scale[j].abs() + 2e-3 * b.abs() + 1e-6,
                "row {t} value {j}: {a} {b}"
            );
        }
    }
}

fn run(gpu: &Gpu, p: &Pipeline, args: &[Arg], grid: [usize; 3]) {
    gpu.run(|enc| enc.dispatch(p, args, grid, [256, 1, 1])).unwrap();
}

fn h16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

/// fp16 bits equal as values (+0 == -0)
fn same(a: u16, b: u16) -> bool {
    a == b || (a | b) & 0x7FFF == 0
}

/// fp16(weight * M * row scale): the kernels' one-hot product (exact in fp16 / f32), then the row scale in f32
fn onehot_ref(w: u16, scale: f32) -> u16 {
    f32_to_f16(f16_to_f32(w) * M * scale)
}

/// Bank arguments of kExpA (`gate`) or kExpB (and kGroupedNax2): the projection's per-expert map, values and row
/// scales.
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

/// kExpA (and kVExpA / kVExpAN) arguments: input xh, idx, the bank (gate/up), output h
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

/// kExpB (and kVExpB / kVExpBN) arguments: inputs h, sdn, idx, the bank (down), output y
fn exp_b_args<'a>(bk: &'a LayerBank, h: &'a Buffer, idx: &'a Buffer, y: &'a Buffer) -> Vec<Arg<'a>> {
    [vec![Arg::from(h), Arg::from(&bk.sdn), Arg::from(idx)], bank_args(bk, false), vec![Arg::from(y)]].concat()
}

/// Decode kernels: every weight through one-hot inputs (kExpA: 2048 pairs, pair c reads M e_c; kExpB: 512 pairs whose
/// Hadamard-domain input is e_c), and kVExpA / kVExpB vs kExpA / kExpB on 2 random rows.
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
                        eprintln!("{name} E{} kExpA row {rp} col {c}: {got} != {want}", ex.e);
                    }
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "{name} E{} (format {}): kExpA one-hot mismatches", ex.e, ex.format);

        let idx = gpu.buffer_from(&vec![ex.e as i32; I]).unwrap();
        run(gpu, &k.exp_b, &exp_b_args(bk, &hd, &idx, &y), [(H * 4 / 256) * 256, I, 1]);
        let (dn, yv) = (&ex.dn, y.to_vec::<u16>());
        let bad = (0..I * H).filter(|&j| !same(yv[j], onehot_ref(dn.w[(j % H) * I + j / H], dn.scale[j % H]))).count();
        assert_eq!(bad, 0, "{name} E{} (format {}): kExpB one-hot mismatches", ex.e, ex.format);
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
    assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kVExpA != kExpA");
    for (mw, p) in &k.exp_aw {
        run(gpu, p, &exp_a_args(bk, &xv, &idx, &hb), [(I / (8 * mw)) * 256, 16, 1]);
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kExpAW (MW {mw}) != kExpA");
    }
    assert!(ha.to_vec::<u16>().iter().any(|&v| v & 0x7FFF != 0), "{name}: kExpA output all zero");
    for (p, yy) in [(&k.exp_b, &ya), (&k.vexp_b, &yb)] {
        run(gpu, p, &exp_b_args(bk, &ha, &idx, yy), [(H * 4 / 256) * 256, 16, 1]);
    }
    assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kVExpB != kExpB");
    for (mw, p) in &k.exp_bw {
        run(gpu, p, &exp_b_args(bk, &ha, &idx, &yb), [(H * 4 / (256 * mw)) * 256, 16, 1]);
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kExpBW (MW {mw}) != kExpB");
    }

    // merged passes of R = 3 / 4 rows (kVExpAN / kVExpBN) vs the decode kernels over the 8 R pairs: rows sharing
    // 0..8 experts with earlier rows (row 3 = row 0 reordered: every expert shared)
    let mut r3 = ids[..8].to_vec();
    r3.reverse();
    let rows = [ids[..8].to_vec(), ids[4..12].to_vec(), [&ids[2..6], &ids[8..12]].concat(), r3];
    for (ri, (pa, pb)) in k.vexp_n.iter().enumerate() {
        let nr = ri + 3;
        let xs: Vec<f32> = (0..nr * H).map(|_| r.f() * 2.0 - 1.0).collect();
        let xv = gpu.buffer_from(&h16(&xs)).unwrap();
        let idx = gpu.buffer_from(&rows[..nr].concat()).unwrap();
        let np = 8 * nr;
        let (ha, hb) = (gpu.buffer(np * I * 2).unwrap(), gpu.buffer(np * I * 2).unwrap());
        let (ya, yb) = (gpu.buffer(np * H * 2).unwrap(), gpu.buffer(np * H * 2).unwrap());
        for (p, hh) in [(&k.exp_a8, &ha), (pa, &hb)] {
            run(gpu, p, &exp_a_args(bk, &xv, &idx, hh), [(I / 8) * 256, np, 1]);
        }
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kVExpAN (R {nr}) != kExpA");
        for (p, yy) in [(&k.exp_b, &ya), (pb, &yb)] {
            run(gpu, p, &exp_b_args(bk, &ha, &idx, yy), [(H * 4 / 256) * 256, np, 1]);
        }
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kVExpBN (R {nr}) != kExpB");
    }

    // verify passes grouped by expert (kVExpAG, kVHad + kVExpBG) of R = 3..16 rows vs the decode kernels over the
    // 8 R pairs: row j takes 8 consecutive experts of a short list from 3 j on, so experts are shared by up to 16 rows
    // (chunks of 8 rows per weight decode)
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
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kVExpAG (R {nr}) != kExpA");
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
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kVExpBG (R {nr}) != kExpB");
    }

    // A1: every pick of passes of R = 1 / 2 / 3 / 8 / 16 rows on the canonical NAX tiles (kXGroup SMIN 1, tiles of
    // at most 16 rows; kXCanA, kVHad + kXCanB): every row's output bit-identical with the 1-row decode kernels, so a row
    // gets the same bits whatever the number of rows of its pass
    for (nr, pg) in k.xcg.iter().filter(|_| k.canon) {
        let nr = *nr;
        let rows: Vec<i32> = (0..nr).flat_map(|j| (0..8).map(|c| ids[(3 * j + c) % n]).collect::<Vec<_>>()).collect();
        let xs: Vec<f32> = (0..nr * H).map(|_| r.f() * 2.0 - 1.0).collect();
        let xv = gpu.buffer_from(&h16(&xs)).unwrap();
        let idx = gpu.buffer_from(&rows).unwrap();
        let np = 8 * nr;
        let b = |n: usize| gpu.buffer(n).unwrap();
        let (gp, st, ct, cnt) = (b(np * 4), b(256 * 16), b(256 * 16), b(16));
        let (gx, ghs) = (b((np + 64) * H * 2), b((np + 64) * I * 2));
        let (ha, hb, hs, ya, yb) = (b(np * I * 2), b(np * I * 2), b(np * I * 2), b(np * H * 2), b(np * H * 2));
        run(gpu, &k.exp_a8, &exp_a_args(bk, &xv, &idx, &ha), [(I / 8) * 256, np, 1]);
        run(gpu, pg, &[Arg::from(&idx), Arg::from(&gp), Arg::from(&st), Arg::from(&ct), Arg::from(&cnt)], [256, 1, 1]);
        assert_eq!(cnt.to_vec::<u32>()[1], 0, "{name}: R {nr}: column tiles with SMIN 1");
        let p = &k.xt;
        gpu.run(|enc| {
            enc.dispatch(&p[0], &[Arg::from(&xv), Arg::from(&gp), Arg::from(&gx)], [H / 8, np, 1], [H / 8, 1, 1])
        })
        .unwrap();
        let a = tile_args(&gx, &gp, &st, &cnt, bank_args(bk, true), &hb);
        gpu.run(|enc| enc.dispatch(&k.xcan[0], &a, [64 * 512, np, 1], [512, 1, 1])).unwrap();
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kXCanA (R {nr}) != kExpA");
        run(gpu, &k.exp_b, &exp_b_args(bk, &ha, &idx, &ya), [(H * 4 / 256) * 256, np, 1]);
        run(gpu, &k.had, &[Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&hs)], [256, nr, 1]);
        gpu.run(|enc| {
            enc.dispatch(&p[1], &[Arg::from(&hs), Arg::from(&gp), Arg::from(&ghs)], [I / 8, np, 1], [I / 8, 1, 1])
        })
        .unwrap();
        let a = tile_args(&ghs, &gp, &st, &cnt, bank_args(bk, false), &yb);
        gpu.run(|enc| enc.dispatch(&k.xcan[1], &a, [32 * 512, np, 1], [512, 1, 1])).unwrap();
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kXCanB (R {nr}) != kExpB");
    }

    // grouped passes (expert tiles): the picks grouped by expert (kXGroup), experts with fewer than XSMIN rows on
    // column tiles, the others on the canonical NAX tiles (kXCanA / kXCanB, tiles of at most 16 rows): every pick
    // bit-identical with kExpA / kExpB. Experts shared by up to all rows (R 64: ~37 rows).
    let p = &k.xt;
    for (nr, pg) in k.xg.iter().filter(|_| k.canon) {
        let nr = *nr;
        let rows: Vec<i32> = (0..nr).flat_map(|j| (0..8).map(|c| ids[(3 * j + c) % n]).collect::<Vec<_>>()).collect();
        let xs: Vec<f32> = (0..nr * H).map(|_| r.f() * 2.0 - 1.0).collect();
        let xv = gpu.buffer_from(&h16(&xs)).unwrap();
        let idx = gpu.buffer_from(&rows).unwrap();
        let np = 8 * nr;
        let b = |n: usize| gpu.buffer(n).unwrap();
        let (gp, st, ct, cnt) = (b(np * 4), b(256 * 16), b(256 * 16), b(16));
        let (gx, ghs) = (b((np + 64) * H * 2), b((np + 64) * I * 2));
        let (ha, hb, hs, ya, yb) = (b(np * I * 2), b(np * I * 2), b(np * I * 2), b(np * H * 2), b(np * H * 2));
        run(gpu, &k.exp_a8, &exp_a_args(bk, &xv, &idx, &ha), [(I / 8) * 256, np, 1]);
        run(gpu, pg, &[Arg::from(&idx), Arg::from(&gp), Arg::from(&st), Arg::from(&ct), Arg::from(&cnt)], [256, 1, 1]);
        gpu.run(|enc| {
            enc.dispatch(&p[0], &[Arg::from(&xv), Arg::from(&gp), Arg::from(&gx)], [H / 8, np, 1], [H / 8, 1, 1])
        })
        .unwrap();
        run(gpu, &p[2], &tile_args(&xv, &gp, &ct, &cnt, bank_args(bk, true), &hb), [(I / 8) * 256, np, 1]);
        let a = tile_args(&gx, &gp, &st, &cnt, bank_args(bk, true), &hb);
        gpu.run(|enc| enc.dispatch(&k.xcan[0], &a, [64 * 512, np, 1], [512, 1, 1])).unwrap();
        let cv = cnt.to_vec::<u32>();
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: R {nr}: kXColA / kXCanA tiles != kExpA");
        // down from the same inputs (kExpA's h)
        run(gpu, &k.exp_b, &exp_b_args(bk, &ha, &idx, &ya), [(H * 4 / 256) * 256, np, 1]);
        run(gpu, &k.had, &[Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&hs)], [256, nr, 1]);
        gpu.run(|enc| {
            enc.dispatch(&p[1], &[Arg::from(&hs), Arg::from(&gp), Arg::from(&ghs)], [I / 8, np, 1], [I / 8, 1, 1])
        })
        .unwrap();
        run(gpu, &p[3], &tile_args(&hs, &gp, &ct, &cnt, bank_args(bk, false), &yb), [(H * 4 / 256) * 256, np, 1]);
        let a = tile_args(&ghs, &gp, &st, &cnt, bank_args(bk, false), &yb);
        gpu.run(|enc| enc.dispatch(&k.xcan[1], &a, [32 * 512, np, 1], [512, 1, 1])).unwrap();
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: R {nr}: kXColB / kXCanB tiles != kExpB");
        eprintln!("{name}: tiles R {nr}: {} canonical NAX tiles, {} column tiles: = kExpA / kExpB", cv[0], cv[1]);
    }
}

/// Prefill: TOPK experts per token for 2048 tokens; kPfMoeTiles tiles (one expert each),
/// kGroupedNax2 gate_up with token t's input M e_t (every gate_up column) and down with row r's input M e_(t mod 512).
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
    assert_eq!(rows, s * TOPK, "{name}: kPfMoeTiles rows");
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
    // the same tiles as column tiles (kPfColA): the same values
    let guc = gpu.buffer(k.rows * 2 * I * 2).unwrap();
    let argc =
        [&[Arg::from(&xb)], &bank_args(bk, true)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&guc)]].concat();
    for (f, (ca, _)) in k.col.iter().enumerate() {
        run(gpu, ca, &argc, [64 * 256, k.nt, 1]);
        let gucv = guc.to_vec::<u16>();
        let badc = (0..rows * 2 * I).filter(|&e| !same(gucv[e], guv[e])).count();
        assert_eq!(badc, 0, "{name}: kPfColA (FAST {f}) vs kGroupedNax2 gate_up one-hot mismatches");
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
    assert_eq!(bad, 0, "{name}: kGroupedNax2 gate_up one-hot mismatches");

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
        assert_eq!(badc, 0, "{name}: kPfColB (FAST {f}) vs kGroupedNax2 down one-hot mismatches");
    }
    let mut bad = 0;
    for r in 0..rows {
        let c = tok_v[r] as usize % I;
        let ex = experts.iter().find(|e| e.e as i32 == idx[pw_v[r] as usize]).unwrap();
        bad += (0..H).filter(|&n| !same(yv[r * H + n], onehot_ref(ex.dn.w[n * I + c], ex.dn.scale[n]))).count();
    }
    assert_eq!(bad, 0, "{name}: kGroupedNax2 down one-hot mismatches");
}

#[test]
fn trellis_formats_against_cpu_decode() {
    let Some(gpu) = common::gpu() else { return };
    let mut cases = vec![
        ("random", synthetic(&gpu, &LEGACY, &Inst3Table::DEFAULT, 12)),
        ("fmt2", synthetic(&gpu, &fmt2_ids(64), &Inst3Table::DEFAULT, 16)),
        ("3inst", synthetic(&gpu, &fmt2_ids(192), &Inst3Table::DEFAULT, 16)),
        ("3inst C5", synthetic(&gpu, &fmt2_ids(192), &c5c8_table(7), 16)),
        ("ext C5/C8", synthetic(&gpu, &ext_ids(), &c5c8_table(9), 24)),
        ("ext mul1 7/8", synthetic(&gpu, &ext_ids(), &c5c8_table(7), 24)),
        ("ext C5 1 / 1.25 bits", synthetic(&gpu, &ext_ids(), &c5_table(), 24)),
    ];
    match std::env::var("MICRINF_TEST_STORE") {
        Ok(dir) => cases.push(("real", real(&gpu, Path::new(&dir)))),
        Err(_) => eprintln!("MICRINF_TEST_STORE not set: random records only"),
    }
    // the routed experts in both orders (A1 canonical with the NAX twins, and the half2 order)
    for canon in [true, false] {
        micrinf_engine_metal::store::set_a1_experts(canon);
        for (name, (bank, experts, codecs)) in &cases {
            let k = Kernels::new(&gpu, H, codecs);
            check_decode(&gpu, &k, bank, experts, name);
            check_prefill(&gpu, &k, bank, experts, name);
            let fmts: Vec<String> = experts.iter().map(|e| format!("E{} f{}", e.e, e.format)).collect();
            eprintln!("{name} (canonical {canon}): {} records bit-exact ({})", experts.len(), fmts.join(", "));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Output hashes on a mixed layer: the exact bits every routed-expert kernel produces on random inputs, pinned by
// constants (decode kernels: taken when they moved to the A1 canonical order, seg_canon), so that a change of the bank layout,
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

/// Record bytes of the non-trellis formats (FP16 0, INT8 1, INT4 4): the trellis kernels must skip these experts.
const SPECIAL_RECORDS: [(i32, usize); 3] = [(0, 6291456), (1, 3194880), (4, 1769472)];

/// Synthetic layer 3: twelve experts of the trellis formats `formats` (in turn) at scattered ids, plus one record of
/// each non-trellis format. Returns the bank, the trellis expert ids, the special ids and the layer's part codecs.
fn mixed(gpu: &Gpu, formats: &[i32], t: &Inst3Table) -> (LayerBank, Vec<i32>, Vec<i32>, Vec<Codec>) {
    let mut r = Rng(77);
    let sgn = |r: &mut Rng, n: usize| (0..n).map(|_| if r.next() & 1 == 0 { 1i8 } else { -1 }).collect::<Vec<_>>();
    let (gsign, dsign) = (sgn(&mut r, 2048), sgn(&mut r, 512));
    let path = std::env::temp_dir().join(format!("micrinf-trellis-mixed-{}.bin", std::process::id()));
    let mut f = File::create(&path).unwrap();
    let (mut index, mut off) = (Vec::new(), 0u64);
    let mut add = |f: &mut File, e: i32, format: i32, rec: &[u8]| {
        let size = rec.len() as u64;
        f.write_all(rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push(IndexEntry { layer: 3, expert: e, format, offset: off, size });
        off += size + pad;
    };
    let tr: Vec<i32> = (0..12).map(|j| (j * 37 + 5) % 256).collect();
    let sp = vec![0, 100, 255];
    for (j, &e) in tr.iter().enumerate() {
        let format = formats[j % formats.len()];
        add(&mut f, e, format, &random_record(&mut r, format, &gsign, &dsign));
    }
    for (&e, (format, size)) in sp.iter().zip(SPECIAL_RECORDS) {
        add(&mut f, e, format, &vec![0x5Au8; size]);
    }
    drop(f);
    let bank = load_layer_bank(gpu, &index, t, &File::open(&path).unwrap(), 3).unwrap();
    std::fs::remove_file(&path).unwrap();
    (bank, tr, sp, codecs_of(&index, t))
}

fn rand_h16(r: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect()
}

/// kPfMoeTiles arguments (the tile list's inputs)
fn tiles_args<'a>(bk: &'a LayerBank, idx: &'a Buffer, prm: &'a Buffer) -> Vec<Arg<'a>> {
    [idx, &bk.emap, prm].map(Arg::from).to_vec()
}

/// (name, FNV-1a 64) of every output, in check order: the formats of the published stores
const MIXED_HASHES: &[(&str, u64)] = &[
    ("kExpA", 0x158c337520cfbffc),
    ("kExpB", 0x4e2026c0dbf46444),
    ("kVExp 2", 0x9f9f40f663dcf7ba),
    ("kVExpN 3", 0x9e1aa5a449d8fc39),
    ("kVExpN 4", 0x89cc7ef497277774),
    ("kGroupedNax2 gate/up", 0x949105ec3d91e31e),
    ("kGroupedNax2 down", 0x09f13764ce2aebc4),
];

/// 3INST ids (2 / 2, 2.5 / 2.5, 3 / 3.5 bits; 4-bit mul1 / 1.5-bit 3INST) in one layer with mul1 records (format 6,
/// fmt2 2 / 2 bits)
const INST3_MIXED: [i32; 6] = [6, 64 + 9, 192 + 9, 192 + 18, 192 + 28, 192 + 40];
/// the same for a layer of the [`INST3_MIXED`] formats (taken from the first 3INST kernels, which are bit-exact with
/// the CPU reference: trellis_formats_against_cpu_decode)
const INST3_HASHES: &[(&str, u64)] = &[
    ("kExpA", 0x5922c61d9977b739),
    ("kExpB", 0x273395dc3d06539d),
    ("kVExp 2", 0x6c7424b66129052f),
    ("kVExpN 3", 0xe598587e82b390fa),
    ("kVExpN 4", 0x1745eda5e37b1003),
    ("kGroupedNax2 gate/up", 0x8d2633502bc6a2e6),
    ("kGroupedNax2 down", 0x1d9cbb11f64a242a),
];

/// the [`INST3_MIXED`] layer read with the C5 table, every 3INST id part 3INST-C5 (max rate code 7)
/// (A1 canonical order; the kernels bit-exact with the CPU reference in trellis_formats_against_cpu_decode)
const C5_HASHES: &[(&str, u64)] = &[
    ("kExpA", 0x32f1c64052bb9877),
    ("kExpB", 0x5275ebd821e17556),
    ("kVExp 2", 0x1ee76c7e38a80171),
    ("kVExpN 3", 0x1c2f66c6b51a5da6),
    ("kVExpN 4", 0x961a11f0117972db),
    ("kGroupedNax2 gate/up", 0x0d85f84b2f56666c),
    ("kGroupedNax2 down", 0xd550e2664c9309d7),
];
/// extended ids (8 / 8, 7 / 4, 2 / 2 bits, 8 / 1.5) with 3INST ids and a mul1 record, the C5 / C8 table
const EXT_MIXED: [i32; 6] = [6, 192 + 28, 256 + 16 * 9 + 9, 256 + 16 * 8 + 5, 256 + 16 + 1, 256 + 16 * 9];
const EXT_HASHES: &[(&str, u64)] = &[
    ("kExpA", 0xb7bc3bd0177e2cd3),
    ("kExpB", 0x77a5a875bd985e29),
    ("kVExp 2", 0xf10c4e17a3e69cde),
    ("kVExpN 3", 0x9f9124bb9a2bb559),
    ("kVExpN 4", 0x58f76b3b6c4e9081),
    ("kGroupedNax2 gate/up", 0xf6dc4b58dade5b43),
    ("kGroupedNax2 down", 0xb7cd3172e7d9c616),
];

#[test]
fn trellis_mixed_layer_hashes() {
    let Some(gpu) = common::gpu() else { return };
    // pinned in the A1 canonical order
    micrinf_engine_metal::store::set_a1_experts(true);
    let hex = |v: &[(&str, u64)]| v.iter().map(|(n, h)| format!("{n} {h:016x}")).collect::<Vec<_>>();
    let d = Inst3Table::DEFAULT;
    let cases = [
        (&LEGACY[..], d, MIXED_HASHES),
        (&INST3_MIXED[..], d, INST3_HASHES),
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
        spec("kExpA").instance(&[("RP", i(1)), ("XDIV", i(8))], &[]),
        spec("kExpB").instance(&[("RB", i(1))], &[]),
        spec("kVExpA").instance(&[("RP", i(1))], &[]),
        spec("kVExpB").instance(&[("RB", i(1))], &[]),
        spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(3))], &[]),
        spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(3))], &[]),
        spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(4))], &[]),
        spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(4))], &[]),
    ];
    let [ea, eb, va, vb, an3, bn3, an4, bn4] = specs::build_for(gpu, &insts, &codecs).unwrap().try_into().ok().unwrap();
    let a = |k: usize| all[k];
    let rows: Vec<i32> = [
        (0..8).map(a).collect::<Vec<_>>(),
        (4..12).map(a).collect(),
        [10, 11, 12, 13, 14, 0, 1, 2].map(a).to_vec(),
        [14, 7, 3, 12, 9, 1, 13, 5].map(a).to_vec(),
    ]
    .concat();
    let mut r = Rng(2026);
    let xh = gpu.buffer_from(&rand_h16(&mut r, 4 * H)).unwrap();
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
        assert_eq!(zero(&hv[pair * I..(pair + 1) * I]), special, "kExpA pair {pair} (E{e})");
        assert_eq!(zero(&yv[pair * H..(pair + 1) * H]), special, "kExpB pair {pair} (E{e})");
    }
    got.push(("kExpA", fnv(&hv)));
    got.push(("kExpB", fnv(&yv)));
    for (n, pa, pb) in [(2, &va, &vb), (3, &an3, &bn3), (4, &an4, &bn4)] {
        let (h2, y2) = (gpu.buffer(8 * n * I * 2).unwrap(), gpu.buffer(8 * n * H * 2).unwrap());
        run(gpu, pa, &exp_a_args(&bk, &xh, &idx, &h2), ga(8 * n));
        // the down pass reads kExpA's h (the same per row: checked by the hash of h2)
        run(gpu, pb, &exp_b_args(&bk, &h, &idx, &y2), gb(8 * n));
        let (h2, y2) = (h2.to_vec::<u16>(), y2.to_vec::<u16>());
        assert_eq!(h2[..], hv[..8 * n * I], "merged gate/up of {n} rows != kExpA");
        assert_eq!(y2[..], yv[..8 * n * H], "merged down of {n} rows != kExpB");
        got.push((["", "", "kVExp 2", "kVExpN 3", "kVExpN 4"][n], fnv(&h2) ^ fnv(&y2).rotate_left(1)));
    }

    // prefill: S tokens x TOPK distinct experts of the layer (specials included: no rows), tile list + grouped GEMMs
    let s = 200;
    let nt = max_tiles(s);
    let insts = [PF_MOE_TILES.instance(&[TOPK as i64, nt as i64, TILE_ROWS as i64])];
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
    let x = gpu.buffer_from(&rand_h16(&mut r, s * H)).unwrap();
    // down inputs: a fixed random row per (token, expert) pair, placed at that pair's row
    let hrows = rand_h16(&mut r, s * TOPK * I);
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
        assert_eq!(nr, s * TOPK - n_special, "kPfMoeTiles rows");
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
            assert_eq!(sr < 0, sp.contains(&pidx[p]), "kPfMoeTiles src of pair {p}");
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
    got.push(("kGroupedNax2 gate/up", hg));
    got.push(("kGroupedNax2 down", hd));
    got
}
