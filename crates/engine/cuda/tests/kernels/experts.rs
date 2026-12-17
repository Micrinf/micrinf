// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The routed-expert kernels: the record formats (FP16, fmt2 mul1, 3INST), decode and prefill passes against a CPU
//! reference, the router and the combine, and the reference vectors (`MICRINF_TEST_DATA`: `trellis_vectors/`,
//! `fmt2_vectors/`, `mul1_vectors/`).
use super::*;

// ------------------------------------------------------------------------------------------------- experts
fn mul1(s: u32) -> f32 {
    let x = s.wrapping_mul(0x83DC_D12D);
    let b = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
    let a = f16_to_f32(0x1EEE);
    let c = f16_to_f32(0xC931);
    r16((1024.0 + b as f32) * a + c)
}

/// Sylvester Hadamard (unnormalized) of x
fn hadamard(x: &[f32]) -> Vec<f32> {
    let mut v: Vec<f64> = x.iter().map(|&a| a as f64).collect();
    let mut hh = 1;
    while hh < v.len() {
        for i in 0..v.len() {
            if i & hh == 0 {
                let (a, b) = (v[i], v[i + hh]);
                v[i] = a + b;
                v[i + hh] = a - b;
            }
        }
        hh *= 2;
    }
    v.iter().map(|&a| a as f32).collect()
}

/// fmt2 states of one tail-biting segment of n bits (the format's reference decode): state t = the 16-bit window at bit
/// p_t = floor((t + 1) n / 128) - floor(n / 128), cyclic, LSB first
fn tb_states(seg: &[u32], n: usize) -> Vec<u32> {
    let bit = |i: usize| (seg[(i % n) >> 5] >> ((i % n) & 31)) & 1;
    (0..128)
        .map(|t| {
            let p = ((t + 1) * n) / 128 - n / 128;
            (0..16).map(|j| bit(p + j) << j).sum()
        })
        .collect()
}

/// The 3INST table of the host reference (store::inst3) and the kernels (c_inst3).
fn use_inst3(c: &Cuda, t: micrinf_engine_cuda::store::Inst3) {
    micrinf_engine_cuda::store::set_inst3(t);
    micrinf_engine_cuda::engine::upload_inst3(c, &t).unwrap();
}

const INST3_C5: [u32; 4] = [936_265_119, 888_060_807, 0x8FFF_9FFF, 0x30E5_2248];

const INST3_C8: [u32; 4] = [293_839_371, 3_955_853_116, 0x9FFF_9FFF, 0x2085_234E];

fn inst3_c5() -> micrinf_engine_cuda::store::Inst3 {
    micrinf_engine_cuda::store::Inst3 { max_code: 7, consts: [INST3_C5; 10] }
}

/// dense weights of an fmt2 matrix (rows4 layout, n bits per segment; mul1, or 3INST when inst): values
/// [rows][segs * 128] (without the scale)
fn tb_dense(words: &[u32], rows: usize, segs: usize, n: usize, inst: bool) -> Vec<f32> {
    let nw = n / 32;
    // 3INST: the process's table (store::inst3, set with the kernels' by use_inst3)
    let code = micrinf_engine_cuda::store::TB_BITS.iter().position(|&b| b == n).unwrap();
    let mut out = vec![0f32; rows * segs * 128];
    for r in 0..rows {
        for s in 0..segs {
            let seg: Vec<u32> = (0..nw).map(|w| words[(((r >> 2) * nw + w) * 4 + (r & 3)) * segs + s]).collect();
            for (t, st) in tb_states(&seg, n).into_iter().enumerate() {
                out[r * segs * 128 + s * 128 + t] = if inst {
                    micrinf_engine_cuda::store::cb_3inst_with(st, micrinf_engine_cuda::store::inst3().consts[code])
                } else {
                    mul1(st)
                };
            }
        }
    }
    out
}

#[test]
fn hadamard_input() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(5);
    let x = hv(&r.vec(2048, 2.0));
    let sign: Vec<i8> = (0..2048).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let (xd, sd, xr) = (dev16(&x), DevBuf::from_slice(&sign).unwrap(), DevBuf::zeroed(4096).unwrap());
    run(&c, "had_in", [1, 1, 1], [256, 1, 1], 0, &HadP { x: xd.ptr, sign: sd.ptr, xr: xr.ptr });
    let sx: Vec<f32> = x.iter().zip(&sign).map(|(&a, &s)| a * s as f32).collect();
    let want: Vec<f32> = hadamard(&sx).iter().map(|v| v / (2048f32).sqrt()).collect();
    check("had_in", &get16(&xr, 2048), &want, 2e-3);
}

/// One expert record of format `f` with random content and its effective matrices: gu [1024][2048] acts on x, dn
/// [2048][512] acts on h = silu(g) u. Trellis records (formats 2, 3, 5, 6) hold random words: every 16-bit window is a
/// valid state. Signs shared by the trellis records of a layer.
struct Rec {
    bytes: Vec<u8>,
    gu: Vec<f32>,
    dn: Vec<f32>,
}

fn expert_record(r: &mut Rng, f: i32, gsign: &[i8], dsign: &[i8]) -> Rec {
    let mut b: Vec<u8> = Vec::new();
    if micrinf_engine_cuda::store::tb_codes(f).is_some() {
        // words per segment and the dense decode of a part (gate_up: down = false)
        let part = |down: bool| -> (usize, Box<dyn Fn(&[u32], usize, usize) -> Vec<f32>>) {
            let (g, d) = micrinf_engine_cuda::store::tb_codes(f).unwrap();
            let n = micrinf_engine_cuda::store::TB_BITS[if down { d } else { g }];
            let inst = micrinf_engine_cuda::store::part_inst(f, down);
            (n / 32, Box::new(move |w, rows, segs| tb_dense(w, rows, segs, n, inst)))
        };
        let mat = |rows: usize, segs: usize, sign: &[i8], b: &mut Vec<u8>, r: &mut Rng| -> Vec<f32> {
            let (nw, dense) = part(segs == 4);
            let words: Vec<u32> = (0..rows * nw * segs).map(|_| r.u() as u32).collect();
            let sc: Vec<f32> = (0..rows).map(|_| 0.02 * (0.5 + r.f()) / ((segs * 128) as f32).sqrt()).collect();
            for w in &words {
                b.extend_from_slice(&w.to_le_bytes());
            }
            for s in &sc {
                b.extend_from_slice(&s.to_le_bytes());
            }
            for s in sign {
                b.push(*s as u8);
            }
            let d = dense(&words, rows, segs);
            // effective W = diag(scale) D H diag(sign): W[r][j] = scale_r sum_t D[r][t] H[t][j] sign_j
            let cols = segs * 128;
            let mut out = vec![0f32; rows * cols];
            for rr in 0..rows {
                let row = hadamard(&d[rr * cols..(rr + 1) * cols]); // H symmetric: (D H)[r] = H D[r]
                for j in 0..cols {
                    out[rr * cols + j] = sc[rr] * row[j] * sign[j] as f32;
                }
            }
            out
        };
        let gu = mat(1024, 16, gsign, &mut b, r);
        let dn = mat(2048, 4, dsign, &mut b, r);
        return Rec { bytes: b, gu, dn };
    }
    // FP16
    let gu = hv(&r.vec(1024 * 2048, 0.02));
    let dn = hv(&r.vec(2048 * 512, 0.02));
    for v in h(&gu).iter().chain(h(&dn).iter()) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    Rec { bytes: b, gu, dn }
}

/// Device copies of up to 256 records and their experts table (rec u64 [256], fmt i32 [256]).
struct Table {
    _bufs: Vec<DevBuf>,
    rec: DevBuf,
    fmt: DevBuf,
}

fn table(recs: &[&[u8]], fmts: &[i32]) -> Table {
    let bufs: Vec<DevBuf> = recs.iter().map(|x| DevBuf::from_slice(x).unwrap()).collect();
    let mut ptrs = vec![0u64; 256];
    let mut fm = vec![0i32; 256];
    for (i, b) in bufs.iter().enumerate() {
        ptrs[i] = b.ptr;
        fm[i] = fmts[i];
    }
    Table { rec: DevBuf::from_slice(&ptrs).unwrap(), fmt: DevBuf::from_slice(&fm).unwrap(), _bufs: bufs }
}

/// Decode / verify path: exp_gate_up, exp_act, exp_down over `idx` (8 routed experts per row of x, rows = idx / 8).
/// Returns gu f32 [pairs][1024] and y fp16 [pairs][2048].
fn run_decode(c: &Cuda, t: &Table, idx: &[i32], x: &[f32], gsign: &[i8]) -> (Vec<f32>, Vec<f32>) {
    let (pairs, rows) = (idx.len(), idx.len() / 8);
    let id = DevBuf::from_slice(idx).unwrap();
    let (xd, sg) = (dev16(x), DevBuf::from_slice(gsign).unwrap());
    let xr = DevBuf::zeroed(rows * 4096).unwrap();
    run(c, "pf_had", [rows as u32, 1, 1], [256, 1, 1], 0, &HadP { x: xd.ptr, sign: sg.ptr, xr: xr.ptr });
    let gu = DevBuf::zeroed(pairs * 1024 * 4).unwrap();
    let act = DevBuf::zeroed(pairs * 512 * 4).unwrap();
    let y = DevBuf::zeroed(pairs * 2048 * 2).unwrap();
    let (rec, fmt) = (t.rec.ptr, t.fmt.ptr);
    run(
        c,
        "exp_gate_up",
        [32, pairs as u32, 1],
        [256, 1, 1],
        0,
        &ExpAP { rec, fmt, idx: id.ptr, x: xd.ptr, xr: xr.ptr, gu: gu.ptr, ..Default::default() },
    );
    run(
        c,
        "exp_act",
        [pairs as u32, 1, 1],
        [256, 1, 1],
        0,
        &ExpActP { rec, fmt, idx: id.ptr, gu: gu.ptr, act: act.ptr, ..Default::default() },
    );
    run(
        c,
        "exp_down",
        [64, pairs as u32, 1],
        [256, 1, 1],
        0,
        &ExpBP { rec, fmt, idx: id.ptr, act: act.ptr, y: y.ptr, ..Default::default() },
    );
    (getf(&gu, pairs * 1024), get16(&y, pairs * 2048))
}

/// Prefill path: the grouped GEMMs (tile of `tile` pairs) with pf_exp_act between them, plan built on the host.
/// Returns gu f32 [pairs][1024] and y fp16 [pairs][2048] (y = W_down h w).
fn run_prefill(
    c: &Cuda,
    t: &Table,
    idx: &[i32],
    x: &[f32],
    w: &[f32],
    gsign: &[i8],
    tile: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (pairs, rows) = (idx.len(), idx.len() / 8);
    let mut offsets = vec![0i32; 257];
    let mut tiles = vec![0i32; 257];
    let mut sorted: Vec<i32> = Vec::with_capacity(pairs);
    for e in 0..256 {
        offsets[e] = sorted.len() as i32;
        let n0 = sorted.len();
        sorted.extend((0..pairs as i32).filter(|&p| idx[p as usize] == e as i32));
        tiles[e + 1] = tiles[e] + (sorted.len() - n0).div_ceil(tile) as i32;
    }
    offsets[256] = sorted.len() as i32;
    let id = DevBuf::from_slice(idx).unwrap();
    let (xd, sg) = (dev16(x), DevBuf::from_slice(gsign).unwrap());
    let xr = DevBuf::zeroed(rows * 4096).unwrap();
    run(c, "pf_had", [rows as u32, 1, 1], [256, 1, 1], 0, &HadP { x: xd.ptr, sign: sg.ptr, xr: xr.ptr });
    let (od, td, sd, wd) = (
        DevBuf::from_slice(&offsets).unwrap(),
        DevBuf::from_slice(&tiles).unwrap(),
        DevBuf::from_slice(&sorted).unwrap(),
        DevBuf::from_slice(w).unwrap(),
    );
    let gu = DevBuf::zeroed(pairs * 1024 * 4).unwrap();
    let act = DevBuf::zeroed(pairs * 512 * 2).unwrap();
    let y = DevBuf::zeroed(pairs * 2048 * 2).unwrap();
    let gp = PfGroupedP {
        rec: t.rec.ptr,
        fmt: t.fmt.ptr,
        x: xd.ptr,
        xr: xr.ptr,
        offsets: od.ptr,
        tiles: td.ptr,
        sorted: sd.ptr,
        w: wd.ptr,
        gu: gu.ptr,
        y: y.ptr,
    };
    let smem = (2 * (tile + 128) * 72 * 2).max(tile * 128 * 4) as u32;
    let nt = tiles[256] as u32;
    let gu_k: &'static str = Box::leak(format!("pf_grouped_gu_{tile}").into_boxed_str());
    let dn_k: &'static str = Box::leak(format!("pf_grouped_dn_{tile}").into_boxed_str());
    run(c, gu_k, [nt, 1024 / 128, 1], [256, 1, 1], smem, &gp);
    run(
        c,
        "pf_exp_act",
        [pairs as u32, 1, 1],
        [256, 1, 1],
        0,
        &PfActP { rec: t.rec.ptr, fmt: t.fmt.ptr, idx: id.ptr, gu: gu.ptr, act: act.ptr },
    );
    run(c, dn_k, [nt, 2048 / 128, 1], [256, 1, 1], smem, &PfGroupedP { x: act.ptr, ..gp });
    (getf(&gu, pairs * 1024), get16(&y, pairs * 2048))
}

/// Max relative errors (gate_up, down) of a routed pair against effective matrices: gate_up against W_gu x, down
/// against W_down h * wy with h = silu(g) u of the kernel's gate_up output (`wy`: the routing weight folded into y).
fn pair_errors(gu_mat: &[f32], dn_mat: &[f32], x: &[f32], gu: &[f32], y: &[f32], wy: f32) -> (f32, f32) {
    let gref = matvec(gu_mat, x, 1024, 2048);
    let hh: Vec<f32> = (0..512).map(|i| silu(gu[i]) * gu[512 + i]).collect();
    let yref: Vec<f32> = matvec(dn_mat, &hh, 2048, 512).iter().map(|v| v * wy).collect();
    (err(gu, &gref), err(y, &yref))
}

#[test]
fn experts_fmt2_decode() {
    // fmt2: every rate code in both parts (equal rates), then mixed ones next to FP16 records (format 0)
    experts_decode(26, [64, 73, 82, 91, 100, 109, 118, 127], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_decode(27, [67, 84, 101, 126, 120, 0, 0, 71], micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_3inst_decode() {
    // extended records 256 + 16 c_gu + c_dn: every rate code in both parts (3INST at codes 0..4, mul1 at 5..7), then
    // mixed with mul1 and FP16 ones
    experts_decode(46, EXT_EQUAL, micrinf_engine_cuda::store::Inst3::QTIP);
    experts_decode(47, EXT_MIXED, micrinf_engine_cuda::store::Inst3::QTIP);
}

/// Extended record ids (256 + 16 c_gu + c_dn) with equal rate codes 0..7 in both parts, and mixed ones with a mul1
/// record (73) and an FP16 one (0).
const EXT_EQUAL: [i32; 8] = [256, 273, 290, 307, 324, 341, 358, 375];

const EXT_MIXED: [i32; 8] = [259, 292, 325, 342, 374, 73, 0, 273];

fn experts_decode(seed: u64, fmts: [i32; 8], t: micrinf_engine_cuda::store::Inst3) {
    let Some(c) = cuda() else { return };
    // the 3INST table of this module and of the host reference (every caller sets its own: each cuda() loads a module)
    use_inst3(&c, t);
    let mut r = Rng(seed);
    let gsign: Vec<i8> = (0..2048).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let dsign: Vec<i8> = (0..512).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let recs: Vec<Rec> = fmts.iter().map(|&f| expert_record(&mut r, f, &gsign, &dsign)).collect();
    for (f, rec) in fmts.iter().zip(&recs) {
        assert_eq!(rec.bytes.len(), micrinf_engine_cuda::store::record_bytes(*f).unwrap(), "format {f} record size");
    }
    let t = table(&recs.iter().map(|x| &x.bytes[..]).collect::<Vec<_>>(), &fmts);
    // decode: one row (the router picks the records in reverse order); verify: two rows, 16 pairs
    for rows in [1usize, 2] {
        let idx: Vec<i32> = (0..8 * rows).map(|k| if k < 8 { 7 - k as i32 } else { ((k * 3) % 8) as i32 }).collect();
        let x = hv(&r.vec(rows * 2048, 1.0));
        let (gu, y) = run_decode(&c, &t, &idx, &x, &gsign);
        for k in 0..idx.len() {
            let e = idx[k] as usize;
            let xs = &x[(k / 8) * 2048..(k / 8 + 1) * 2048];
            let (eg, ed) = pair_errors(
                &recs[e].gu,
                &recs[e].dn,
                xs,
                &gu[k * 1024..(k + 1) * 1024],
                &y[k * 2048..(k + 1) * 2048],
                1.0,
            );
            eprintln!("decode rows {rows} pair {k} format {}: gate_up {eg:.2e} down {ed:.2e}", fmts[e]);
            assert!(eg <= 2e-2 && ed <= 2e-2, "decode format {}: gate_up {eg} down {ed}", fmts[e]);
        }
    }
}

#[test]
fn experts_fmt2_prefill() {
    experts_prefill(36, [64, 73, 82, 91, 100, 109, 118, 127], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_prefill(37, [67, 84, 101, 126, 120, 0, 0, 71], micrinf_engine_cuda::store::Inst3::QTIP);
}

/// The final 3INST constants (C5) at every rate code (store.json inst3 max_rate_code 7): decode and prefill tiles.
#[test]
fn experts_3inst_c5() {
    experts_decode(48, EXT_EQUAL, inst3_c5());
    experts_decode(49, EXT_MIXED, inst3_c5());
    experts_prefill(58, EXT_EQUAL, inst3_c5());
    micrinf_engine_cuda::store::set_inst3(micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_3inst_prefill() {
    experts_prefill(56, EXT_EQUAL, micrinf_engine_cuda::store::Inst3::QTIP);
    experts_prefill(57, EXT_MIXED, micrinf_engine_cuda::store::Inst3::QTIP);
}

fn experts_prefill(seed: u64, fmts: [i32; 8], t: micrinf_engine_cuda::store::Inst3) {
    let Some(c) = cuda() else { return };
    use_inst3(&c, t);
    let mut r = Rng(seed);
    let gsign: Vec<i8> = (0..2048).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let dsign: Vec<i8> = (0..512).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let recs: Vec<Rec> = fmts.iter().map(|&f| expert_record(&mut r, f, &gsign, &dsign)).collect();
    let t = table(&recs.iter().map(|x| &x.bytes[..]).collect::<Vec<_>>(), &fmts);
    // 20 tokens, each routed to all 8 records in a token-dependent order: 20 pairs per expert (two 16-pair tiles)
    let s = 20;
    let idx: Vec<i32> = (0..s * 8).map(|p| ((p % 8 + p / 8) % 8) as i32).collect();
    let x = hv(&r.vec(s * 2048, 1.0));
    let w: Vec<f32> = (0..s * 8).map(|_| 0.05 + 0.2 * r.f()).collect();
    for tile in [16usize, 32, 64, 128] {
        let (gu, y) = run_prefill(&c, &t, &idx, &x, &w, &gsign, tile);
        let mut worst = [(0f32, 0f32); 8];
        for p in 0..s * 8 {
            let e = idx[p] as usize;
            let xs = &x[(p / 8) * 2048..(p / 8 + 1) * 2048];
            let (eg, ed) = pair_errors(
                &recs[e].gu,
                &recs[e].dn,
                xs,
                &gu[p * 1024..(p + 1) * 1024],
                &y[p * 2048..(p + 1) * 2048],
                w[p],
            );
            worst[e] = (worst[e].0.max(eg), worst[e].1.max(ed));
        }
        for e in 0..8 {
            eprintln!("prefill tile {tile} format {}: gate_up {:.2e} down {:.2e}", fmts[e], worst[e].0, worst[e].1);
            assert!(worst[e].0 <= 2e-2 && worst[e].1 <= 2e-2, "prefill tile {tile} format {}: {:?}", fmts[e], worst[e]);
        }
    }
}

/// Records written by vq4/build_trellis_store.py's functions from real codes, with effective matrices from its
/// reconstruction in float64 (micrinf-cuda/trellis_ref.py). Its output is `trellis_vectors/` of MICRINF_TEST_DATA.
#[test]
fn experts_reference_records() {
    let Some(dir) = common::data("trellis_vectors") else { return };
    let Some(c) = cuda() else { return };
    let list = std::fs::read_to_string(dir.join("records.txt")).unwrap();
    let rd = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let f32s =
        |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let gsign: Vec<i8> = rd("gsign.i8").iter().map(|&v| v as i8).collect();
    let mut r = Rng(26);
    for line in list.lines().filter(|l| !l.trim().is_empty()) {
        // <name> <format>
        let mut it = line.split_whitespace();
        let (name, f) = (it.next().unwrap(), it.next().unwrap().parse::<i32>().unwrap());
        let bytes = rd(&format!("{name}.rec"));
        assert_eq!(bytes.len(), micrinf_engine_cuda::store::record_bytes(f).unwrap(), "{name}: record size");
        let gu_mat = f32s(rd(&format!("{name}.gu.f32")));
        let dn_mat = f32s(rd(&format!("{name}.dn.f32")));
        let t = table(&[&bytes[..]], &[f]);
        // decode (one row) and verify (two rows): all pairs on the one record
        let mut worst_dec = (0f32, 0f32);
        for rows in [1usize, 2] {
            let idx = vec![0i32; 8 * rows];
            let x = hv(&r.vec(rows * 2048, 1.0));
            let (gu, y) = run_decode(&c, &t, &idx, &x, &gsign);
            for k in (0..idx.len()).step_by(7) {
                let xs = &x[(k / 8) * 2048..(k / 8 + 1) * 2048];
                let (eg, ed) =
                    pair_errors(&gu_mat, &dn_mat, xs, &gu[k * 1024..(k + 1) * 1024], &y[k * 2048..(k + 1) * 2048], 1.0);
                worst_dec = (worst_dec.0.max(eg), worst_dec.1.max(ed));
            }
        }
        // prefill: 5 tokens, one 16-pair tile (only expert 0 is in the table: the other pairs' experts are skipped)
        let s = 5;
        let idx: Vec<i32> = (0..s * 8).map(|p| if p % 8 == p / 8 % 8 { 0 } else { 1 + (p % 8) as i32 }).collect();
        let x = hv(&r.vec(s * 2048, 1.0));
        let w: Vec<f32> = (0..s * 8).map(|_| 0.05 + 0.2 * r.f()).collect();
        let (gu, y) = run_prefill(&c, &t, &idx, &x, &w, &gsign, 16);
        let mut worst_pf = (0f32, 0f32);
        for p in (0..s * 8).filter(|&p| idx[p] == 0) {
            let xs = &x[(p / 8) * 2048..(p / 8 + 1) * 2048];
            let (eg, ed) =
                pair_errors(&gu_mat, &dn_mat, xs, &gu[p * 1024..(p + 1) * 1024], &y[p * 2048..(p + 1) * 2048], w[p]);
            worst_pf = (worst_pf.0.max(eg), worst_pf.1.max(ed));
        }
        eprintln!(
            "{name} (format {f}): decode gate_up {:.2e} down {:.2e} | prefill gate_up {:.2e} down {:.2e} (max |err| / max |ref|)",
            worst_dec.0, worst_dec.1, worst_pf.0, worst_pf.1
        );
        assert!(worst_dec.0.max(worst_dec.1).max(worst_pf.0).max(worst_pf.1) <= 2e-2, "{name}: error above 2e-2");
    }
}

// ------------------------------------------------------------------------------------------------- router, combine
#[test]
fn router_and_combine() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(9);
    let lg = hv(&r.vec(256, 2.0));
    let (ld, idx, w) = (dev16(&lg), DevBuf::zeroed(32).unwrap(), DevBuf::zeroed(16).unwrap());
    run(&c, "router_topk", [1, 1, 1], [256, 1, 1], 0, &RouterP { logits: ld.ptr, idx: idx.ptr, w: w.ptr });
    let mut ord: Vec<usize> = (0..256).collect();
    ord.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
    let m = lg.iter().cloned().fold(f32::MIN, f32::max);
    let p: Vec<f32> = lg.iter().map(|x| (x - m).exp()).collect();
    let top: f32 = ord[..8].iter().map(|&i| p[i]).sum();
    let got_i: Vec<i32> = idx.to_vec().unwrap();
    assert_eq!(got_i[..8].iter().map(|&x| x as usize).collect::<Vec<_>>(), ord[..8].to_vec(), "router top-8");
    check("router weights", &get16(&w, 8), &ord[..8].iter().map(|&i| p[i] / top).collect::<Vec<_>>(), 2e-3);
    // combine
    let y = hv(&r.vec(8 * 2048, 1.0));
    let wv = hv(&[0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]);
    let sh = hv(&r.vec(2048, 1.0));
    let sg = hv(&[0.7]);
    let inj = hv(&[1.0, 1.5, 0.5, 2.0]);
    let hx0 = hv(&r.vec(8192, 4.0));
    let (yd, wd, shd, sgd, ijd, hx) = (dev16(&y), dev16(&wv), dev16(&sh), dev16(&sg), dev16(&inj), dev16(&hx0));
    run(
        &c,
        "moe_combine",
        [8, 1, 1],
        [256, 1, 1],
        0,
        &CombineP { y: yd.ptr, w: wd.ptr, sh: shd.ptr, sg: sgd.ptr, inj: ijd.ptr, hx: hx.ptr, ..Default::default() },
    );
    let got = get16(&hx, 8192);
    let upd: Vec<f32> = (0..8192).map(|i| got[i] - hx0[i]).collect();
    let want: Vec<f32> = (0..8192)
        .map(|i| {
            let rr = i % 2048;
            let z: f32 = (0..8).map(|k| y[k * 2048 + rr] * wv[k]).sum::<f32>() + sg[0] * sh[rr];
            z * inj[i / 2048]
        })
        .collect();
    check("moe_combine (update)", &upd, &want, 1e-2);
}

/// fmt2 test vectors (`fmt2_vectors/` of MICRINF_TEST_DATA: raw files from the format's reference implementation): the segment states
/// of every rate (this file's reference decode), the 3INST codebook (every state, on the CPU and in a kernel), and exact
/// weights from the decode kernels for the test records read as mul1 (64..127) and 3INST (the reference's ids 192..255,
/// run as the extended ids 256 + 16 c_gu + c_dn with the same rate codes and the same bytes): one-hot rotated inputs at
/// the wrapping and middle columns of the first and last segments give each row's CB_RAW[state] x scale x sqrt(cols)
/// (gate_up, f32) and its fp16 (down).
#[test]
fn fmt2_test_vectors() {
    let Some(dir) = common::data("fmt2_vectors") else { return };
    let rd = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let u32s =
        |b: Vec<u8>| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let f32s =
        |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    for (c, &n) in micrinf_engine_cuda::store::TB_BITS.iter().enumerate().take(8) {
        let words = u32s(rd(&format!("seg_c{c}.u32")));
        let want: Vec<u32> =
            rd(&format!("seg_c{c}.u16")).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
        for (s, seg) in words.chunks_exact(n / 32).enumerate() {
            assert_eq!(tb_states(seg, n), want[s * 128..(s + 1) * 128], "rate {c} segment {s}");
        }
    }
    // 3INST: every state's value (the kernels' instPair and store::cb_3inst), the 56 picked states (fp16 rounding
    // cases, ties to even) and the values of the random segments
    let f16s = |b: Vec<u8>| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    let cb = f16s(rd("cb_3inst.f16"));
    for (st, &v) in cb.iter().enumerate() {
        assert_eq!(f32_to_f16(micrinf_engine_cuda::store::cb_3inst(st as u32)), v, "3INST state {st}");
    }
    let picked = f16s(rd("inst_states.u16"));
    for (st, &v) in picked.iter().zip(&f16s(rd("inst_values.f16"))) {
        assert_eq!(cb[*st as usize], v, "3INST picked state {st}");
    }
    for (c, &n) in micrinf_engine_cuda::store::TB_BITS.iter().enumerate().take(8) {
        let words = u32s(rd(&format!("seg_c{c}.u32")));
        let want = f16s(rd(&format!("seg_3inst_c{c}.f16")));
        for (s, seg) in words.chunks_exact(n / 32).enumerate() {
            let got: Vec<u16> = tb_states(seg, n).iter().map(|&st| cb[st as usize]).collect();
            assert_eq!(got, want[s * 128..(s + 1) * 128], "3INST rate {c} segment {s}");
        }
    }
    let Some(c) = cuda() else { return };
    let out = DevBuf::zeroed(65536 * 2).unwrap();
    run(&c, "tb_codebook", [128, 1, 1], [256, 1, 1], 0, &TbCodebookP { out: out.ptr, inst: 1, code: 0 });
    let got: Vec<u16> =
        out.bytes(0, 65536 * 2).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got, cb, "3INST codebook (kernel)");
    let list = |name: &str| -> Vec<i32> {
        std::fs::read_to_string(dir.join(name)).unwrap().lines().filter_map(|l| l.trim().parse().ok()).collect()
    };
    // record f's decoded rows (tag "": rec_f.gu.f32, else rec_f.<tag>.gu.f32) from the decode kernels, exactly
    let check_record = |f: i32, tag: &str| {
        let bytes = rd(&format!("rec_{f}.bin"));
        // the reference's 3INST ids 192..255 (8 c_gu + c_dn) as the extended ids of the same codes
        let fid = if (192..256).contains(&f) { 256 + 16 * ((f - 192) >> 3) + ((f - 192) & 7) } else { f };
        assert_eq!(bytes.len(), micrinf_engine_cuda::store::record_bytes(fid).unwrap(), "record {f} size");
        let dot = if tag.is_empty() { String::new() } else { format!(".{tag}") };
        let (gu_rows, dn_rows) = (f32s(rd(&format!("rec_{f}{dot}.gu.f32"))), f32s(rd(&format!("rec_{f}{dot}.dn.f32"))));
        let t = table(&[&bytes[..]], &[fid]);
        let id = DevBuf::from_slice(&[0i32]).unwrap();
        // gate_up: xr one-hot at column j (fp16 1.0)
        let (rows_gu, rows_dn) = ([0usize, 1, 2, 3, 511, 512, 1023], [0usize, 1, 2, 3, 2047]);
        for j in [0usize, 1, 2, 64, 125, 126, 127, 1920, 1921, 2045, 2046, 2047] {
            let mut x = vec![0f32; 2048];
            x[j] = 1.0;
            let (xd, gu) = (dev16(&x), DevBuf::zeroed(1024 * 4).unwrap());
            let p = ExpAP {
                rec: t.rec.ptr,
                fmt: t.fmt.ptr,
                idx: id.ptr,
                x: xd.ptr,
                xr: xd.ptr,
                gu: gu.ptr,
                ..Default::default()
            };
            run(&c, "exp_gate_up", [32, 1, 1], [256, 1, 1], 0, &p);
            let g = getf(&gu, 1024);
            for (i, &r) in rows_gu.iter().enumerate() {
                assert_eq!(
                    g[r],
                    gu_rows[i * 2048 + j] * (2048f32).sqrt(),
                    "format {f}{dot} gate_up row {r} column {j}"
                );
            }
        }
        // down: act one-hot at column j
        for j in [0usize, 1, 2, 63, 64, 126, 127, 384, 509, 510, 511] {
            let mut a = vec![0f32; 512];
            a[j] = 1.0;
            let (ad, y) = (DevBuf::from_slice(&a).unwrap(), DevBuf::zeroed(2048 * 2).unwrap());
            run(
                &c,
                "exp_down",
                [64, 1, 1],
                [256, 1, 1],
                0,
                &ExpBP { rec: t.rec.ptr, fmt: t.fmt.ptr, idx: id.ptr, act: ad.ptr, y: y.ptr, ..Default::default() },
            );
            let yv = get16(&y, 2048);
            for (i, &r) in rows_dn.iter().enumerate() {
                assert_eq!(
                    yv[r],
                    r16(dn_rows[i * 512 + j] * (512f32).sqrt()),
                    "format {f}{dot} down row {r} column {j}"
                );
            }
        }
        eprintln!("fmt2 record {f}{dot}: exact");
    };
    for f in list("list.txt") {
        check_record(f, "");
    }
    // stores with a 3INST table: QTIP's constants at every rate code, then the final C5 constants (codebook values
    // on the CPU and in the kernel, the picked rounding cases, the random segments, the records' rows)
    if !dir.join("list_c5.txt").exists() {
        eprintln!("no C5 vectors in {}: skipped", dir.display());
        return;
    }
    use_inst3(&c, micrinf_engine_cuda::store::Inst3 { max_code: 7, ..micrinf_engine_cuda::store::Inst3::QTIP });
    for f in list("list_all3i.txt") {
        check_record(f, "all3i");
    }
    let t5 = u32s(rd("inst3_c5.u32"));
    for code in 0..8 {
        assert_eq!(t5[4 * code..4 * code + 4], INST3_C5, "C5 table code {code}");
    }
    use_inst3(&c, inst3_c5());
    let cb5 = f16s(rd("cb_c5.f16"));
    for (st, &v) in cb5.iter().enumerate() {
        assert_eq!(f32_to_f16(micrinf_engine_cuda::store::cb_3inst_with(st as u32, INST3_C5)), v, "C5 state {st}");
    }
    for (st, &v) in f16s(rd("c5_states.u16")).iter().zip(&f16s(rd("c5_values.f16"))) {
        assert_eq!(cb5[*st as usize], v, "C5 picked state {st}");
    }
    for code in [0, 4, 7] {
        run(&c, "tb_codebook", [128, 1, 1], [256, 1, 1], 0, &TbCodebookP { out: out.ptr, inst: 1, code });
        let got: Vec<u16> =
            out.bytes(0, 65536 * 2).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, cb5, "C5 codebook (kernel, rate code {code})");
    }
    for (code, &n) in micrinf_engine_cuda::store::TB_BITS.iter().enumerate().take(8) {
        let words = u32s(rd(&format!("seg_c{code}.u32")));
        let want = f16s(rd(&format!("seg_c5_c{code}.f16")));
        for (s, seg) in words.chunks_exact(n / 32).enumerate() {
            let got: Vec<u16> = tb_states(seg, n).iter().map(|&st| cb5[st as usize]).collect();
            assert_eq!(got, want[s * 128..(s + 1) * 128], "C5 rate {code} segment {s}");
        }
    }
    for f in list("list_c5.txt") {
        check_record(f, "c5");
    }
    // extended records (spec 8.2 draft): rate codes 8 / 9 (7 / 8 bits) with the C8 constants, ids 256 + 16 c_gu + c_dn
    if dir.join("list_ext.txt").exists() {
        let te = u32s(rd("inst3_ext.u32"));
        let mut t = micrinf_engine_cuda::store::Inst3 { max_code: 9, consts: [[0; 4]; 10] };
        for code in 0..10 {
            t.consts[code].copy_from_slice(&te[4 * code..4 * code + 4]);
        }
        assert_eq!((t.consts[0], t.consts[8]), (INST3_C5, INST3_C8), "extended table");
        use_inst3(&c, t);
        let cb8 = f16s(rd("cb_c8.f16"));
        for (st, &v) in cb8.iter().enumerate() {
            assert_eq!(f32_to_f16(micrinf_engine_cuda::store::cb_3inst_with(st as u32, INST3_C8)), v, "C8 state {st}");
        }
        run(&c, "tb_codebook", [128, 1, 1], [256, 1, 1], 0, &TbCodebookP { out: out.ptr, inst: 1, code: 9 });
        let got: Vec<u16> =
            out.bytes(0, 65536 * 2).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, cb8, "C8 codebook (kernel, rate code 9)");
        for code in [8usize, 9] {
            let n = micrinf_engine_cuda::store::TB_BITS[code];
            let words = u32s(rd(&format!("seg_c{code}.u32")));
            let states: Vec<u32> = rd(&format!("seg_c{code}.u16"))
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
                .collect();
            let want = f16s(rd(&format!("seg_c8_c{code}.f16")));
            for (s, seg) in words.chunks_exact(n / 32).enumerate() {
                let st = tb_states(seg, n);
                assert_eq!(st, states[s * 128..(s + 1) * 128], "rate {code} segment {s} states");
                let got: Vec<u16> = st.iter().map(|&x| cb8[x as usize]).collect();
                assert_eq!(got, want[s * 128..(s + 1) * 128], "C8 rate {code} segment {s}");
            }
        }
        for f in list("list_ext.txt") {
            check_record(f, "ext");
        }
        // C8 tensors (spec 8.2 v2): an 8 x 256 tensor in both layouts against the reference W (f64 transform) and
        // its row-5 lookup; the two layouts decode alike
        let (rows, cols) = (8usize, 256usize);
        let sc = f32s(rd("t8_scales.bin"));
        let sg: Vec<i8> = rd("t8_signs.bin").iter().map(|&b| b as i8).collect();
        let want = f32s(rd("t8_W.bin"));
        let cb = micrinf_engine_cuda::c8::codebook(micrinf_engine_cuda::c8::C8);
        let mut got = [vec![0f32; rows * cols], vec![0f32; rows * cols]];
        for (li, (file, rows4)) in [("t8_words_rows4.bin", true), ("t8_words_rows1.bin", false)].iter().enumerate() {
            let w = u32s(rd(file));
            let c = micrinf_engine_cuda::c8::Coded {
                n: 1024,
                rows4: *rows4,
                consts: micrinf_engine_cuda::c8::C8,
                mul1: false,
            };
            for r in 0..rows {
                micrinf_engine_cuda::c8::decode_row(&w, sc[r], &sg, r, c, &cb, &mut got[li][r * cols..(r + 1) * cols]);
            }
        }
        assert_eq!(got[0], got[1], "C8 tensor: rows4 and rows1 decode alike");
        let wmax = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (&g, &w)) in got[0].iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-5 * wmax, "C8 tensor W[{}][{}]: {g} vs {w}", i / cols, i % cols);
        }
        // Part B v3: C5 768-bit and C8 896-bit tensors in both layouts, the SSD embedding rows (one H2048-style
        // transform over the row: here 256 columns)
        for (p, n, k) in [("t5", 768usize, micrinf_engine_cuda::c8::C5), ("t7", 896, micrinf_engine_cuda::c8::C8)] {
            if !dir.join(format!("{p}_W.bin")).exists() {
                continue;
            }
            let sc = f32s(rd(&format!("{p}_scales.bin")));
            let sg: Vec<i8> = rd(&format!("{p}_signs.bin")).iter().map(|&b| b as i8).collect();
            let want = f32s(rd(&format!("{p}_W.bin")));
            let cbk = micrinf_engine_cuda::c8::codebook(k);
            let mut got = [vec![0f32; rows * cols], vec![0f32; rows * cols]];
            for (li, rows4) in [true, false].iter().enumerate() {
                let w = u32s(rd(&format!("{p}_words_{}.bin", if *rows4 { "rows4" } else { "rows1" })));
                let c = micrinf_engine_cuda::c8::Coded { n, rows4: *rows4, consts: k, mul1: false };
                for r in 0..rows {
                    micrinf_engine_cuda::c8::decode_row(
                        &w,
                        sc[r],
                        &sg,
                        r,
                        c,
                        &cbk,
                        &mut got[li][r * cols..(r + 1) * cols],
                    );
                }
            }
            assert_eq!(got[0], got[1], "{p}: rows4 and rows1 decode alike");
            let wmax = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (&g, &w)) in got[0].iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-5 * wmax, "{p} W[{}][{}]: {g} vs {w}", i / cols, i % cols);
            }
            let r5 = f32s(rd(&format!("{p}_row5.bin")));
            for (j, (&g, &w)) in got[0][5 * cols..6 * cols].iter().zip(&r5).enumerate() {
                assert!((g - w).abs() <= 1e-5 * wmax, "{p} row 5 column {j}: {g} vs {w}");
            }
        }
        if dir.join("es_file.bin").exists() {
            let es = micrinf_engine_cuda::c8::SsdRows::from_parts(
                &dir.join("es_file.bin"),
                4096,
                256,
                f32s(rd("es_scales.f32")),
                rd("es_signs.i8").iter().map(|&b| b as i8).collect(),
                micrinf_engine_cuda::c8::Coded {
                    n: 1024,
                    rows4: false,
                    consts: micrinf_engine_cuda::c8::C8,
                    mul1: false,
                },
            )
            .unwrap();
            let want = f32s(rd("es_rows.f32"));
            let mut h = vec![0u16; 256];
            for t in 0..4 {
                es.row(t, &mut h).unwrap();
                for (j, (&g, &w)) in h.iter().zip(&want[t * 256..(t + 1) * 256]).enumerate() {
                    // the engine's FP16 row: the reference f32 rounded once
                    let w16 = f16_to_f32(f32_to_f16(w));
                    assert!(
                        (f16_to_f32(g) - w16).abs() <= 2e-3 * w.abs().max(1e-4),
                        "SSD embed row {t} column {j}: {} vs {w}",
                        f16_to_f32(g)
                    );
                }
            }
        }
        // C8 n-gram table (Part C): record decode against fmt2_ref.ngram_row, block addresses of local rows
        if dir.join("ng_records.u8").exists() {
            let rec = rd("ng_records.u8");
            let signs: Vec<i8> = rd("ng_signs.i8").iter().map(|&b| b as i8).collect();
            let want = f32s(rd("ng_rows.f32"));
            let fmt = micrinf_engine_cuda::ngram::RowFmt::C8 { cb: cb.clone(), signs };
            let mut out = vec![0f32; 128];
            for (i, r) in rec.chunks_exact(132).enumerate() {
                fmt.decode(r, &mut out);
                let w = &want[i * 128..(i + 1) * 128];
                let m = w.iter().fold(0f32, |a, v| a.max(v.abs()));
                for (j, (&g, &x)) in out.iter().zip(w).enumerate() {
                    assert!((g - x).abs() <= 1e-5 * m, "n-gram row {i} value {j}: {g} vs {x}");
                }
            }
            let offs: Vec<i64> =
                rd("ng_offsets.i64").chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            for (&r, &o) in [0u64, 1, 30, 31, 61, 62, 1_250_027].iter().zip(&offs) {
                assert_eq!(micrinf_engine_cuda::ngram::c8_offset(r), o as u64, "n-gram local row {r}");
            }
        }
        let row5 = f32s(rd("t8_row5.bin"));
        for (j, (&g, &w)) in got[0][5 * cols..6 * cols].iter().zip(&row5).enumerate() {
            assert!((g - w).abs() <= 1e-5 * wmax, "C8 lookup row 5 column {j}: {g} vs {w}");
        }
    }
    use_inst3(&c, micrinf_engine_cuda::store::Inst3::QTIP);
}

/// Extended records (ids 409, 389, 273) with every part mul1 (inst3 max_rate_code -1): the one-hot decode kernels
/// reproduce the reference rows (fmt2-mul1-testvectors.npz, exported raw to `mul1_vectors/` of MICRINF_TEST_DATA) exactly, as the fmt2_test_vectors check does for the other formats.
#[test]
fn fmt2_mul1_c_gpu_decode() {
    let Some(dir) = common::data("mul1_vectors") else { return };
    let rd = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let f32s =
        |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let Some(c) = cuda() else { return };
    use_inst3(&c, micrinf_engine_cuda::store::Inst3 { max_code: -1, ..micrinf_engine_cuda::store::Inst3::QTIP });
    let (rows_gu, rows_dn) = ([0usize, 1, 2, 3, 511, 512, 1023], [0usize, 1, 2, 3, 2047]);
    for f in [409i32, 389, 273] {
        let bytes = rd(&format!("m_rec_ext_{f}.u8"));
        assert_eq!(bytes.len(), micrinf_engine_cuda::store::record_bytes(f).unwrap(), "record {f} size");
        let gu_rows = f32s(rd(&format!("m_rec_ext_{f}_gate_up_rows.f32")));
        let dn_rows = f32s(rd(&format!("m_rec_ext_{f}_down_rows.f32")));
        let t = table(&[&bytes[..]], &[f]);
        let id = DevBuf::from_slice(&[0i32]).unwrap();
        for j in [0usize, 1, 2, 64, 125, 126, 127, 1920, 1921, 2045, 2046, 2047] {
            let mut x = vec![0f32; 2048];
            x[j] = 1.0;
            let (xd, gu) = (dev16(&x), DevBuf::zeroed(1024 * 4).unwrap());
            let p = ExpAP {
                rec: t.rec.ptr,
                fmt: t.fmt.ptr,
                idx: id.ptr,
                x: xd.ptr,
                xr: xd.ptr,
                gu: gu.ptr,
                ..Default::default()
            };
            run(&c, "exp_gate_up", [32, 1, 1], [256, 1, 1], 0, &p);
            let g = getf(&gu, 1024);
            for (i, &r) in rows_gu.iter().enumerate() {
                assert_eq!(
                    g[r],
                    gu_rows[i * 2048 + j] * (2048f32).sqrt(),
                    "mul1 format {f} gate_up row {r} column {j}"
                );
            }
        }
        for j in [0usize, 1, 2, 63, 64, 126, 127, 384, 509, 510, 511] {
            let mut a = vec![0f32; 512];
            a[j] = 1.0;
            let (ad, y) = (DevBuf::from_slice(&a).unwrap(), DevBuf::zeroed(2048 * 2).unwrap());
            run(
                &c,
                "exp_down",
                [64, 1, 1],
                [256, 1, 1],
                0,
                &ExpBP { rec: t.rec.ptr, fmt: t.fmt.ptr, idx: id.ptr, act: ad.ptr, y: y.ptr, ..Default::default() },
            );
            let yv = get16(&y, 2048);
            for (i, &r) in rows_dn.iter().enumerate() {
                assert_eq!(
                    yv[r],
                    r16(dn_rows[i * 512 + j] * (512f32).sqrt()),
                    "mul1 format {f} down row {r} column {j}"
                );
            }
        }
        eprintln!("mul1 record {f}: exact");
    }
    use_inst3(&c, micrinf_engine_cuda::store::Inst3::QTIP);
}
