//! Routed-expert trellis kernels on records of every trellis format (2, 3, 5, 6 = 4-, 6-, 3- and 2-bit) against a CPU
//! decode of the record (state t of a segment = bits k t .. k t + 15 of its bit stream, the weight = mul1(state) in
//! fp16, as the store builder writes them). One-hot inputs read every weight of a record back through the kernels:
//! bit for bit through the decode down projection (kExpB) and the prefill grouped GEMM (kPfMoeTiles + kGroupedNax2,
//! gate_up and down), through the decode gate_up (kExpA) up to the swiglu's exp. The 2-row verify kernels (kVExpA,
//! kVExpB) are bit-identical per row with the decode kernels on random inputs. The records are loaded through
//! store::load_layer_bank (per-format banks, slot tables, sign check).
//! Random records of each format (three per format in one synthetic layer) always; with MICRINF_TEST_STORE=<store dir>
//! (a model's d4p-rows4/) also real records: the layer with the most trellis formats, two experts per format.
//! Run:  cargo test --release -p micrinf-engine-metal --test trellis_experts -- --nocapture
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
mod common;

use std::{fs::File, io::Write, os::unix::fs::FileExt, path::Path};

use micrinf_engine_metal::{
    gpu::{Arg, Buffer, Gpu, Pipeline},
    npy::{f16_to_f32, f32_to_f16},
    prefill::{
        kernels::{build as pf_build, PF_GROUPED_NAX2, PF_MOE_TILES},
        max_tiles, TILE_ROWS,
    },
    specs::{self, b, i, spec},
    store::{load_layer_bank, read_index, trellis_layout, IndexEntry, LayerBank, TrellisMat, TRELLIS_FORMATS},
};

const H: usize = 2048;
const I: usize = 512;
const TOPK: usize = 8;
/// one-hot input value (fp16 1024: v * M exact in fp16 for every mul1 value)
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

/// mul1: fp16((1024 + bytesum(s * 0x83DCD12D)) * h(0x1EEE) + h(0xC931)) (exact in f32 before the fp16 rounding)
fn mul1(s: u32) -> u16 {
    let x = s.wrapping_mul(0x83DC_D12D);
    let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
    f32_to_f16((1024.0 + bsum as f32) * f16_to_f32(0x1EEE) + f16_to_f32(0xC931))
}

/// One trellis matrix of a record: weights (fp16 bits, [rows][cols], column = segment * 128 + t) and row scales.
struct Mat {
    w: Vec<u16>,
    scale: Vec<f32>,
}

fn decode(rec: &[u8], m: &TrellisMat) -> Mat {
    let (k, nw, segs, cols) = (m.kb, m.nw, m.segs, m.cols());
    let word = |r: usize, w: usize, s: usize| -> u64 {
        if w >= nw {
            return 0;
        }
        let o = m.vals + 4 * (((r / 4 * nw + w) * 4 + r % 4) * segs + s);
        u32::from_le_bytes(rec[o..o + 4].try_into().unwrap()) as u64
    };
    let mut w = vec![0u16; m.rows * cols];
    for r in 0..m.rows {
        for s in 0..segs {
            for t in 0..128 {
                let bit = k * t;
                let win = (word(r, bit / 32, s) | (word(r, bit / 32 + 1, s) << 32)) >> (bit % 32);
                w[r * cols + s * 128 + t] = mul1((win & 0xFFFF) as u32);
            }
        }
    }
    let scale = (0..m.rows).map(|r| f32::from_le_bytes(rec[m.scale + 4 * r..m.scale + 4 * r + 4].try_into().unwrap()));
    Mat { w, scale: scale.collect() }
}

struct Expert {
    e: usize,
    format: i32,
    gu: Mat,
    dn: Mat,
}

impl Expert {
    fn new(e: usize, format: i32, rec: &[u8]) -> Expert {
        let (gu, dn, _) = trellis_layout(format).unwrap();
        Expert { e, format, gu: decode(rec, &gu), dn: decode(rec, &dn) }
    }
}

/// A random record of `format`: uniform random code words (every 16-bit window is a valid state), row scales
/// ~ U(0.5, 1.5) 1e-3 (gate_up) / 1e-2 (down), the given signs.
fn random_record(r: &mut Rng, format: i32, gsign: &[i8], dsign: &[i8]) -> Vec<u8> {
    let (gu, dn, total) = trellis_layout(format).unwrap();
    let mut rec = vec![0u8; total];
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

/// Synthetic layer 0 in a temporary experts.bin: expert e has format TRELLIS_FORMATS[e % 4] (three per format), one
/// set of signs.
fn synthetic(gpu: &Gpu) -> (LayerBank, Vec<Expert>) {
    let mut r = Rng(5);
    let sgn = |r: &mut Rng, n: usize| (0..n).map(|_| if r.next() & 1 == 0 { 1i8 } else { -1 }).collect::<Vec<_>>();
    let (gsign, dsign) = (sgn(&mut r, 2048), sgn(&mut r, 512));
    let path = std::env::temp_dir().join(format!("micrinf-trellis-test-{}.bin", std::process::id()));
    let mut f = File::create(&path).unwrap();
    let (mut index, mut experts, mut off) = (Vec::new(), Vec::new(), 0u64);
    for e in 0..12 {
        let format = TRELLIS_FORMATS[e % 4];
        let rec = random_record(&mut r, format, &gsign, &dsign);
        let size = rec.len() as u64;
        f.write_all(&rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push(IndexEntry { layer: 0, expert: e as i32, format, offset: off, size });
        experts.push(Expert::new(e, format, &rec));
        off += size + pad;
    }
    drop(f);
    let bank = load_layer_bank(gpu, &index, &File::open(&path).unwrap(), 0).unwrap();
    std::fs::remove_file(&path).unwrap();
    (bank, experts)
}

/// The layer of a real store with the most trellis formats (first such layer), two experts per format.
fn real(gpu: &Gpu, dir: &Path) -> (LayerBank, Vec<Expert>) {
    let index = read_index(&dir.join("index.npy")).unwrap();
    let bin = File::open(dir.join("experts.bin")).unwrap();
    let nfmt =
        |l: i32| TRELLIS_FORMATS.iter().filter(|&&f| index.iter().any(|e| e.layer == l && e.format == f)).count();
    let layer = (0..=index.iter().map(|e| e.layer).max().unwrap()).max_by_key(|&l| (nfmt(l), -l)).unwrap();
    let mut experts = Vec::new();
    for f in TRELLIS_FORMATS {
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
            experts.push(Expert::new(e.expert as usize, f, &rec));
        }
    }
    let counts: Vec<String> = TRELLIS_FORMATS
        .iter()
        .map(|&f| format!("format {f}: {}", index.iter().filter(|e| e.layer == layer && e.format == f).count()))
        .collect();
    eprintln!("real store: layer {layer} ({})", counts.join(", "));
    (load_layer_bank(gpu, &index, &bin, layer).unwrap(), experts)
}

struct Kernels {
    exp_a1: Pipeline,
    exp_a8: Pipeline,
    exp_b: Pipeline,
    vexp_a: Pipeline,
    vexp_b: Pipeline,
    vexp_n: [(Pipeline, Pipeline); 2],
    tiles: Pipeline,
    nax_gu: Pipeline,
    nax_dn: Pipeline,
    rows: usize,
    nt: usize,
}

impl Kernels {
    fn new(gpu: &Gpu, tokens: usize) -> Kernels {
        let (q8a, q8b) = (&["qw", "qsc", "qb"][..], &["qdw", "qds", "qdb"][..]);
        let exp_a = |xdiv| spec("kExpA").instance(&[("RP", i(1)), ("HAS_Q8", b(false)), ("XDIV", i(xdiv))], q8a);
        let insts = vec![
            exp_a(1),
            exp_a(8),
            spec("kExpB").instance(&[("RB", i(1)), ("HAS_Q8", b(false))], q8b),
            spec("kVExpA").instance(&[("RP", i(1))], q8a),
            spec("kVExpB").instance(&[("RB", i(1))], q8b),
            spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(3))], q8a),
            spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(3))], q8b),
            spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(4))], q8a),
            spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(4))], q8b),
        ];
        let [exp_a1, exp_a8, exp_b, vexp_a, vexp_b, an3, bn3, an4, bn4] =
            specs::build(gpu, &insts).unwrap().try_into().ok().unwrap();
        let nt = max_tiles(tokens);
        let ts = TILE_ROWS as i64;
        let insts = vec![
            PF_MOE_TILES.instance(&[TOPK as i64, nt as i64, ts]),
            PF_GROUPED_NAX2.instance(&[H as i64, 2 * I as i64, ts, 128, 64, 8, 1, 1]),
            PF_GROUPED_NAX2.instance(&[I as i64, H as i64, ts, 128, 64, 8, 1, 0]),
        ];
        let [tiles, nax_gu, nax_dn] = pf_build(gpu, &insts).unwrap().try_into().ok().unwrap();
        Kernels {
            exp_a1,
            exp_a8,
            exp_b,
            vexp_a,
            vexp_b,
            vexp_n: [(an3, bn3), (an4, bn4)],
            tiles,
            nax_gu,
            nax_dn,
            rows: tokens * TOPK,
            nt,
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

/// Bank and slot-table arguments of kExpA (`gate`) or kExpB: slots, qslot, the 4 banks, the INT8 dummies.
fn bank_args<'a>(bk: &'a LayerBank, qslot: &'a Buffer, dummy: &'a Buffer, gate: bool) -> Vec<Arg<'a>> {
    let mut v = vec![Arg::from(&bk.tslot), Arg::from(&bk.t3slot), Arg::from(&bk.t5slot), Arg::from(&bk.t6slot)];
    v.push(Arg::from(qslot));
    let banks = if gate {
        [&bk.gv, &bk.gs, &bk.gv3, &bk.gs3, &bk.gv5, &bk.gs5, &bk.gv6, &bk.gs6]
    } else {
        [&bk.dv, &bk.ds, &bk.dv3, &bk.ds3, &bk.dv5, &bk.ds5, &bk.dv6, &bk.ds6]
    };
    v.extend(banks.map(Arg::from));
    v.extend([Arg::from(dummy), Arg::from(dummy), Arg::from(dummy)]);
    v
}

/// Decode kernels: every weight through one-hot inputs (kExpA: 2048 pairs, pair c reads M e_c; kExpB: 512 pairs whose
/// Hadamard-domain input is e_c), and kVExpA / kVExpB vs kExpA / kExpB on 2 random rows.
fn check_decode(gpu: &Gpu, k: &Kernels, bk: &LayerBank, experts: &[Expert], name: &str) {
    let qslot = gpu.buffer_from(&[-1i32; 256]).unwrap();
    let dummy = gpu.buffer(16).unwrap();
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
        let mut args = vec![Arg::from(&xh), Arg::from(&xh), Arg::from(&idx)];
        args.extend(bank_args(bk, &qslot, &dummy, true));
        args.push(Arg::from(&h));
        run(gpu, &k.exp_a1, &args, [(I / 8) * 256, H, 1]);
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
        let mut args = vec![Arg::from(&hd), Arg::from(&bk.sdn), Arg::from(&idx)];
        args.extend(bank_args(bk, &qslot, &dummy, false));
        args.push(Arg::from(&y));
        run(gpu, &k.exp_b, &args, [(H * 4 / 256) * 256, I, 1]);
        let (dn, yv) = (&ex.dn, y.to_vec::<u16>());
        let bad = (0..I * H).filter(|&j| !same(yv[j], onehot_ref(dn.w[(j % H) * I + j / H], dn.scale[j % H]))).count();
        assert_eq!(bad, 0, "{name} E{} (format {}): kExpB one-hot mismatches", ex.e, ex.format);
    }

    // verify pass of 2 rows of 8 distinct experts each (the tested ones first, then other trellis experts of the
    // layer): row 1 shares 4 of row 0's experts
    let mut ids: Vec<i32> = experts.iter().map(|e| e.e as i32).collect();
    for b in [&bk.tslot, &bk.t3slot, &bk.t5slot, &bk.t6slot] {
        for (e, &s) in b.to_vec::<i32>().iter().enumerate() {
            if s >= 0 && !ids.contains(&(e as i32)) {
                ids.push(e as i32);
            }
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
        let mut args = vec![Arg::from(&xv), Arg::from(&xv), Arg::from(&idx)];
        args.extend(bank_args(bk, &qslot, &dummy, true));
        args.push(Arg::from(hh));
        run(gpu, p, &args, grid);
    }
    assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kVExpA != kExpA");
    assert!(ha.to_vec::<u16>().iter().any(|&v| v & 0x7FFF != 0), "{name}: kExpA output all zero");
    for (p, yy) in [(&k.exp_b, &ya), (&k.vexp_b, &yb)] {
        let mut args = vec![Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&idx)];
        args.extend(bank_args(bk, &qslot, &dummy, false));
        args.push(Arg::from(yy));
        run(gpu, p, &args, [(H * 4 / 256) * 256, 16, 1]);
    }
    assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kVExpB != kExpB");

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
            let mut args = vec![Arg::from(&xv), Arg::from(&xv), Arg::from(&idx)];
            args.extend(bank_args(bk, &qslot, &dummy, true));
            args.push(Arg::from(hh));
            run(gpu, p, &args, [(I / 8) * 256, np, 1]);
        }
        assert_eq!(ha.to_vec::<u16>(), hb.to_vec::<u16>(), "{name}: kVExpAN (R {nr}) != kExpA");
        for (p, yy) in [(&k.exp_b, &ya), (pb, &yb)] {
            let mut args = vec![Arg::from(&ha), Arg::from(&bk.sdn), Arg::from(&idx)];
            args.extend(bank_args(bk, &qslot, &dummy, false));
            args.push(Arg::from(yy));
            run(gpu, p, &args, [(H * 4 / 256) * 256, np, 1]);
        }
        assert_eq!(ya.to_vec::<u16>(), yb.to_vec::<u16>(), "{name}: kVExpBN (R {nr}) != kExpB");
    }
}

/// Prefill: TOPK experts per token for 2048 tokens; kPfMoeTiles tiles (k bits and slot of each expert's format),
/// kGroupedNax2 gate_up with token t's input M e_t (every gate_up column) and down with row r's input M e_(t mod 512).
fn check_prefill(gpu: &Gpu, k: &Kernels, bk: &LayerBank, experts: &[Expert], name: &str) {
    let s = k.rows / TOPK;
    // token t's pairs: the first (up to) TOPK experts from position t on (every expert gets rows of every token)
    let n = experts.len().min(TOPK);
    let idx: Vec<i32> = (0..s * TOPK).map(|p| experts[(p % TOPK + p / TOPK) % n].e as i32).collect();
    let idxb = gpu.buffer_from(&idx).unwrap();
    let prm = gpu.buffer_from(&[s as i32]).unwrap();
    let tiles = gpu.buffer(k.nt * 16).unwrap();
    let (tok, pw, src) =
        (gpu.buffer(k.rows * 4).unwrap(), gpu.buffer(k.rows * 4).unwrap(), gpu.buffer(k.rows * 4).unwrap());
    let cnt = gpu.buffer(16).unwrap();
    let args =
        [&idxb, &bk.tslot, &bk.t3slot, &bk.t5slot, &bk.t6slot, &prm, &tiles, &tok, &pw, &src, &cnt].map(Arg::from);
    gpu.run(|enc| enc.dispatch(&k.tiles, &args, [1024, 1, 1], [1024, 1, 1])).unwrap();
    let (cnt, tl, tok_v, pw_v) = (cnt.to_vec::<i32>(), tiles.to_vec::<i32>(), tok.to_vec::<i32>(), pw.to_vec::<i32>());
    let rows = cnt[0] as usize;
    assert_eq!(rows, s * TOPK, "{name}: kPfMoeTiles rows");
    let slots: Vec<Vec<i32>> =
        [&bk.tslot, &bk.t3slot, &bk.t5slot, &bk.t6slot].iter().map(|b| b.to_vec::<i32>()).collect();
    for t in 0..cnt[1] as usize {
        let (slot, kb, row0) = (tl[t * 4], tl[t * 4 + 1], tl[t * 4 + 2] as usize);
        let ex = experts.iter().find(|e| e.e as i32 == idx[pw_v[row0] as usize]).unwrap();
        let fi = TRELLIS_FORMATS.iter().position(|&f| f == ex.format).unwrap();
        assert_eq!((kb, slot), ([4, 6, 3, 2][fi], slots[fi][ex.e]), "{name}: tile {t} of E{}", ex.e);
    }

    let mut x = vec![0u16; s * H];
    for t in 0..s {
        x[t * H + t % H] = f32_to_f16(M);
    }
    let xb = gpu.buffer_from(&x).unwrap();
    let gu = gpu.buffer(k.rows * 2 * I * 2).unwrap();
    let banks = [&bk.gv, &bk.gs, &bk.gv3, &bk.gs3, &bk.gv5, &bk.gs5, &bk.gv6, &bk.gs6].map(Arg::from);
    let args = [&[Arg::from(&xb)], &banks[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&gu)]].concat();
    run(gpu, &k.nax_gu, &args, [(2 * I / 128) * 256, k.nt, 1]);
    let guv = gu.to_vec::<u16>();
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
    let banks = [&bk.dv, &bk.ds, &bk.dv3, &bk.ds3, &bk.dv5, &bk.ds5, &bk.dv6, &bk.ds6].map(Arg::from);
    let args = [&[Arg::from(&hb)], &banks[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&ye)]].concat();
    run(gpu, &k.nax_dn, &args, [(H / 128) * 256, k.nt, 1]);
    let yv = ye.to_vec::<u16>();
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
    let k = Kernels::new(&gpu, H);
    let mut cases = vec![("random", synthetic(&gpu))];
    match std::env::var("MICRINF_TEST_STORE") {
        Ok(dir) => cases.push(("real", real(&gpu, Path::new(&dir)))),
        Err(_) => eprintln!("MICRINF_TEST_STORE not set: random records only"),
    }
    for (name, (bank, experts)) in &cases {
        check_decode(&gpu, &k, bank, experts, name);
        check_prefill(&gpu, &k, bank, experts, name);
        let fmts: Vec<String> = experts.iter().map(|e| format!("E{} f{}", e.e, e.format)).collect();
        eprintln!("{name}: {} records bit-exact ({})", experts.len(), fmts.join(", "));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Output hashes on a mixed layer: the exact bits every routed-expert kernel produces on random inputs, pinned by
// constants (taken from the kernels before the trellis format table refactor), so that a change of the bank layout,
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

/// Synthetic layer 3: three experts of every trellis format at scattered ids, plus one record of each non-trellis
/// format. Returns the bank, the trellis expert ids and the special ids.
fn mixed(gpu: &Gpu) -> (LayerBank, Vec<i32>, Vec<i32>) {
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
        let format = TRELLIS_FORMATS[j % 4];
        add(&mut f, e, format, &random_record(&mut r, format, &gsign, &dsign));
    }
    for (&e, (format, size)) in sp.iter().zip(SPECIAL_RECORDS) {
        add(&mut f, e, format, &vec![0x5Au8; size]);
    }
    drop(f);
    let bank = load_layer_bank(gpu, &index, &File::open(&path).unwrap(), 3).unwrap();
    std::fs::remove_file(&path).unwrap();
    (bank, tr, sp)
}

fn rand_h16(r: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect()
}

/// kExpA arguments: inputs x, xh, idx, the bank (gate/up), output h
fn exp_a_args<'a>(
    bk: &'a LayerBank,
    q: &'a (Buffer, Buffer),
    xh: &'a Buffer,
    idx: &'a Buffer,
    h: &'a Buffer,
) -> Vec<Arg<'a>> {
    let mut v = vec![Arg::from(xh), Arg::from(xh), Arg::from(idx)];
    v.extend(bank_args(bk, &q.0, &q.1, true));
    v.push(Arg::from(h));
    v
}

/// kExpB arguments: inputs h, sdn, idx, the bank (down), output y
fn exp_b_args<'a>(
    bk: &'a LayerBank,
    q: &'a (Buffer, Buffer),
    h: &'a Buffer,
    idx: &'a Buffer,
    y: &'a Buffer,
) -> Vec<Arg<'a>> {
    let mut v = vec![Arg::from(h), Arg::from(&bk.sdn), Arg::from(idx)];
    v.extend(bank_args(bk, &q.0, &q.1, false));
    v.push(Arg::from(y));
    v
}

/// kPfMoeTiles arguments (the tile list's inputs)
fn tiles_args<'a>(bk: &'a LayerBank, idx: &'a Buffer, prm: &'a Buffer) -> Vec<Arg<'a>> {
    [idx, &bk.tslot, &bk.t3slot, &bk.t5slot, &bk.t6slot, prm].map(Arg::from).to_vec()
}

/// kGroupedNax2 bank arguments (gate/up or down)
fn nax_bank_args(bk: &LayerBank, gate: bool) -> Vec<Arg<'_>> {
    let b = if gate {
        [&bk.gv, &bk.gs, &bk.gv3, &bk.gs3, &bk.gv5, &bk.gs5, &bk.gv6, &bk.gs6]
    } else {
        [&bk.dv, &bk.ds, &bk.dv3, &bk.ds3, &bk.dv5, &bk.ds5, &bk.dv6, &bk.ds6]
    };
    b.map(Arg::from).to_vec()
}

/// (name, FNV-1a 64) of every output, in check order
const MIXED_HASHES: &[(&str, u64)] = &[
    ("kExpA", 0xeee365db085c8f63),
    ("kExpB", 0x30396395dbea170a),
    ("kVExp 2", 0x157469bd95c1f71c),
    ("kVExpN 3", 0x4933da2b7843d463),
    ("kVExpN 4", 0x8e91a2f0bf88a177),
    ("kGroupedNax2 gate/up", 0x949105ec3d91e31e),
    ("kGroupedNax2 down", 0x09f13764ce2aebc4),
];

#[test]
fn trellis_mixed_layer_hashes() {
    let Some(gpu) = common::gpu() else { return };
    let (bk, tr, sp) = mixed(&gpu);
    let all: Vec<i32> = [&tr[..], &sp[..]].concat();
    let mut got: Vec<(&str, u64)> = Vec::new();
    let q = (gpu.buffer_from(&[-1i32; 256]).unwrap(), gpu.buffer(16).unwrap());

    // decode / verify / merged passes: 4 rows of 8 experts each (every format and the specials, shared across rows)
    let insts = vec![
        spec("kExpA").instance(&[("RP", i(1)), ("HAS_Q8", b(false)), ("XDIV", i(8))], &["qw", "qsc", "qb"]),
        spec("kExpB").instance(&[("RB", i(1)), ("HAS_Q8", b(false))], &["qdw", "qds", "qdb"]),
        spec("kVExpA").instance(&[("RP", i(1))], &["qw", "qsc", "qb"]),
        spec("kVExpB").instance(&[("RB", i(1))], &["qdw", "qds", "qdb"]),
        spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(3))], &["qw", "qsc", "qb"]),
        spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(3))], &["qdw", "qds", "qdb"]),
        spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(4))], &["qw", "qsc", "qb"]),
        spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(4))], &["qdw", "qds", "qdb"]),
    ];
    let [ea, eb, va, vb, an3, bn3, an4, bn4] = specs::build(&gpu, &insts).unwrap().try_into().ok().unwrap();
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
    run(&gpu, &ea, &exp_a_args(&bk, &q, &xh, &idx, &h), ga(32));
    run(&gpu, &eb, &exp_b_args(&bk, &q, &h, &idx, &y), gb(32));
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
        run(&gpu, pa, &exp_a_args(&bk, &q, &xh, &idx, &h2), ga(8 * n));
        // the down pass reads kExpA's h (the same per row: checked by the hash of h2)
        run(&gpu, pb, &exp_b_args(&bk, &q, &h, &idx, &y2), gb(8 * n));
        let (h2, y2) = (h2.to_vec::<u16>(), y2.to_vec::<u16>());
        assert_eq!(h2[..], hv[..8 * n * I], "merged gate/up of {n} rows != kExpA");
        assert_eq!(y2[..], yv[..8 * n * H], "merged down of {n} rows != kExpB");
        got.push((["", "", "kVExp 2", "kVExpN 3", "kVExpN 4"][n], fnv(&h2) ^ fnv(&y2).rotate_left(1)));
    }

    // prefill: S tokens x TOPK distinct experts of the layer (specials included: no rows), tile list + grouped GEMMs
    let s = 200;
    let nt = max_tiles(s);
    let ts = TILE_ROWS as i64;
    let insts = vec![
        PF_MOE_TILES.instance(&[TOPK as i64, nt as i64, ts]),
        PF_GROUPED_NAX2.instance(&[H as i64, 2 * I as i64, ts, 128, 64, 8, 1, 1]),
        PF_GROUPED_NAX2.instance(&[I as i64, H as i64, ts, 128, 64, 8, 1, 0]),
    ];
    let [ptiles, pgu, pdn] = pf_build(&gpu, &insts).unwrap().try_into().ok().unwrap();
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
        let args =
            [&[Arg::from(&x)], &nax_bank_args(&bk, true)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&gu)]]
                .concat();
        run(&gpu, &pgu, &args, [(2 * I / 128) * 256, nt, 1]);
        let mut hh = vec![0u16; s * TOPK * I];
        for rr in 0..nr {
            let p = pwv[rr] as usize;
            hh[rr * I..(rr + 1) * I].copy_from_slice(&hrows[p * I..(p + 1) * I]);
        }
        let hb = gpu.buffer_from(&hh).unwrap();
        let ye = gpu.buffer(s * TOPK * H * 2).unwrap();
        let args =
            [&[Arg::from(&hb)], &nax_bank_args(&bk, false)[..], &[Arg::from(&tiles), Arg::from(&tok), Arg::from(&ye)]]
                .concat();
        run(&gpu, &pdn, &args, [(H / 128) * 256, nt, 1]);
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

    for (n, v) in &got {
        eprintln!("    (\"{n}\", 0x{v:016x}),");
    }
    if MIXED_HASHES.is_empty() {
        eprintln!("MIXED_HASHES empty: nothing to compare");
    } else {
        assert_eq!(got, MIXED_HASHES, "output hashes of the mixed layer");
    }
}
