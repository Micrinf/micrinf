// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Kernel tests: every decode kernel on random data against a CPU reference in f32/f64 (the reference follows the
//! op definitions of the model, rounding only where the kernel's contract says fp16). Skipped without a CUDA device.
//! Run: cargo test --release -p micrinf-engine-cuda --test kernels -- --test-threads 1
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::cuda::{launch, Cuda, DevBuf};
use micrinf_engine_cuda::params::*;
use micrinf_engine_cuda::util::{f16_to_f32, f32_to_f16};

// ------------------------------------------------------------------------------------------------- helpers
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        ((self.u() >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    fn n(&mut self) -> f32 {
        // approx normal
        (0..4).map(|_| self.f()).sum::<f32>() - 2.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.n() * s).collect()
    }
}
fn h(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}
fn r16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}
fn hv(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| r16(x)).collect()
}
fn dev16(v: &[f32]) -> DevBuf {
    DevBuf::from_slice(&h(v)).unwrap()
}
fn get16(b: &DevBuf, n: usize) -> Vec<f32> {
    let v: Vec<u16> = b.to_vec().unwrap();
    v[..n].iter().map(|&x| f16_to_f32(x)).collect()
}
fn getf(b: &DevBuf, n: usize) -> Vec<f32> {
    let v: Vec<f32> = b.to_vec().unwrap();
    v[..n].to_vec()
}
fn cuda() -> Option<Cuda> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(Cuda::new().unwrap())
}
fn run<T: Copy>(c: &Cuda, name: &'static str, grid: [u32; 3], block: [u32; 3], smem: u32, p: &T) {
    launch(c.func(name).unwrap(), grid, block, smem, &c.stream, p).unwrap();
    c.stream.sync().unwrap();
}
/// max |a - b| / max |b|
fn err(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    a.iter().zip(b).fold(0f32, |e, (x, y)| e.max((x - y).abs())) / m
}
fn check(what: &str, a: &[f32], b: &[f32], tol: f32) {
    let e = err(a, b);
    eprintln!("{what}: max rel err {e:.2e}");
    assert!(a.iter().all(|x| x.is_finite()), "{what}: non-finite output");
    assert!(e <= tol, "{what}: error {e} > {tol}; got {:?} want {:?}", &a[..4.min(a.len())], &b[..4.min(b.len())]);
}

/// MLX-style affine INT8 g128 weights: (u8 [n][k], s, b fp16 [n][k/128]) and the dequantized f32 matrix.
#[allow(dead_code)] // n, k: for debugging
struct Q8 {
    q: Vec<u8>,
    s: Vec<f32>,
    b: Vec<f32>,
    w: Vec<f32>,
    n: usize,
    k: usize,
}
fn q8(r: &mut Rng, n: usize, k: usize, sc: f32) -> Q8 {
    let g = k / 128;
    let q: Vec<u8> = (0..n * k).map(|_| (r.u() & 255) as u8).collect();
    let s: Vec<f32> = (0..n * g).map(|_| r16(sc * (0.5 + r.f()) / 128.0)).collect();
    let b: Vec<f32> = (0..n * g).map(|i| r16(-128.0 * s[i] + sc * 0.1 * r.n())).collect();
    let w = (0..n * k).map(|i| s[i / 128] * q[i] as f32 + b[i / 128]).collect();
    Q8 { q, s, b, w, n, k }
}
struct Q8Dev {
    q: DevBuf,
    s: DevBuf,
    b: DevBuf,
}
fn q8dev(w: &Q8) -> Q8Dev {
    Q8Dev { q: DevBuf::from_slice(&w.q).unwrap(), s: dev16(&w.s), b: dev16(&w.b) }
}
fn matvec(w: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    (0..n).map(|r| (0..k).map(|i| w[r * k + i] as f64 * x[i] as f64).sum::<f64>() as f32).collect()
}
fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sig(x)
}

// ------------------------------------------------------------------------------------------------- GEMVs
#[test]
fn qmv8_plain_variants() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(1);
    for (name, rows, n, k) in [
        ("qmv8_plain_l32_s1", 32, 12288, 2048),
        ("qmv8_plain_l32_s2", 16, 2048, 4096),
        ("qmv8_plain_l32_s4", 8, 1024, 2048),
        ("qmv8_plain_l32_s8", 4, 256, 8192),
        ("qmv8_direct_l32_s1", 32, 12288, 2048),
        ("qmv8_direct_l32_s8", 4, 256, 8192),
    ] {
        let w = q8(&mut r, n, k, 0.05);
        let x = hv(&r.vec(k, 1.0));
        let d = q8dev(&w);
        let (xd, y) = (dev16(&x), DevBuf::zeroed(n * 2).unwrap());
        let p = QmvP {
            w: d.q.ptr,
            s: d.s.ptr,
            b: d.b.ptr,
            x: xd.ptr,
            y: y.ptr,
            k: k as i32,
            n: n as i32,
            eps: 1e-6,
            ..Default::default()
        };
        let smem = if name.contains("direct") { 0 } else { ((k + k / 16) * 4) as u32 };
        run(&c, name, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
        check(name, &get16(&y, n), &matvec(&w.w, &x, n, k), 2e-3);
    }
}

#[test]
fn qmv8_inject_swiglu() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(2);
    // inject: hx[s N + r] += fp16(fp16(y) * inj[s])
    let (n, k) = (2048, 4096);
    let w = q8(&mut r, n, k, 0.05);
    let d = q8dev(&w);
    let x = hv(&r.vec(k, 1.0));
    let hx0 = hv(&r.vec(4 * n, 10.0));
    let inj = hv(&[0.5, 1.5, 1.0, 0.25]);
    let (xd, hx, ij) = (dev16(&x), dev16(&hx0), dev16(&inj));
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: xd.ptr,
        inj: ij.ptr,
        y: hx.ptr,
        k: k as i32,
        n: n as i32,
        ..Default::default()
    };
    run(&c, "qmv8_inject_l32_s2", [(n / 16) as u32, 1, 1], [256, 1, 1], ((k + k / 16) * 4) as u32, &p);
    // the direct-x variant on top (the update applied twice)
    run(&c, "qmv8_injectd_l32_s2", [(n / 16) as u32, 1, 1], [256, 1, 1], 0, &p);
    let y: Vec<f32> = matvec(&w.w, &x, n, k).iter().map(|v| 2.0 * v).collect();
    let want: Vec<f32> = (0..4 * n).map(|i| hx0[i] + y[i % n] * inj[i / n]).collect();
    let got = get16(&hx, 4 * n);
    let upd: Vec<f32> = got.iter().zip(&hx0).map(|(a, b)| a - b).collect();
    let wupd: Vec<f32> = want.iter().zip(&hx0).map(|(a, b)| a - b).collect();
    check("qmv8_inject (update)", &upd, &wupd, 2e-2);
    // swiglu: x = silu(g) * u
    let (n, k) = (2048, 512);
    let w = q8(&mut r, n, k, 0.05);
    let d = q8dev(&w);
    let gu = hv(&r.vec(2 * k, 2.0));
    let (gd, y) = (dev16(&gu), DevBuf::zeroed(n * 2).unwrap());
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: gd.ptr,
        y: y.ptr,
        k: k as i32,
        n: n as i32,
        ..Default::default()
    };
    run(&c, "qmv8_swiglu_l32_s1", [(n / 32) as u32, 1, 1], [256, 1, 1], ((k + k / 16) * 4) as u32, &p);
    let xin: Vec<f32> = (0..k).map(|i| silu(gu[i]) * gu[k + i]).collect();
    check("qmv8_swiglu", &get16(&y, n), &matvec(&w.w, &xin, n, k), 5e-3);
}

/// hyper-connection reference: (mixed, inj, dn, bi) for bus hx, norm weight nw, down / up, block inject bw
fn hyper_ref(
    hx: &[f32],
    nw: &[f32],
    down: &Q8,
    up: &Q8,
    bw: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let hh = 2048;
    let mut hn = vec![0f32; 4 * hh];
    for s in 0..4 {
        let ss: f64 = hx[s * hh..(s + 1) * hh].iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / ((ss / hh as f64) + 1e-6).sqrt();
        for i in 0..hh {
            hn[s * hh + i] = (hx[s * hh + i] as f64 * inv * (1.0 + nw[s * hh + i] as f64)) as f32;
        }
    }
    let dn = matvec(&down.w, &hn, 256, 8192);
    let t: Vec<f32> = dn.iter().map(|&v| silu(v / 4.0)).collect();
    let upv = matvec(&up.w, &t, 8192, 256);
    let mixed: Vec<f32> =
        (0..hh).map(|cc| (0..4).map(|s| sig(upv[s * hh + cc]) * hn[s * hh + cc]).sum::<f32>() / 4.0).collect();
    let (bi, inj) = match bw {
        Some(bw) => {
            let bi = matvec(bw, &hn, 4, 8192);
            let inj = bi.iter().map(|&b| 2.0 * sig(b / 4.0)).collect();
            (bi, inj)
        }
        None => (vec![], vec![]),
    };
    (mixed, inj, dn, bi)
}

#[test]
fn qmv8_hyper() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(3);
    let down = q8(&mut r, 256, 8192, 0.02);
    let up = q8(&mut r, 8192, 256, 0.05);
    let hx = hv(&r.vec(8192, 3.0));
    let nw = hv(&r.vec(8192, 0.1));
    let bw = hv(&r.vec(4 * 8192, 0.01));
    let (dd, ud) = (q8dev(&down), q8dev(&up));
    let (hxd, nwd, bwd) = (dev16(&hx), dev16(&nw), dev16(&bw));
    let (hn, bip, dn, mixed, inj) = (
        DevBuf::zeroed(16384).unwrap(),
        DevBuf::zeroed(64).unwrap(),
        DevBuf::zeroed(512).unwrap(),
        DevBuf::zeroed(4096).unwrap(),
        DevBuf::zeroed(16).unwrap(),
    );
    run(
        &c,
        "hyper_norm",
        [4, 1, 1],
        [256, 1, 1],
        0,
        &HnP { hx: hxd.ptr, nw: nwd.ptr, bw: bwd.ptr, hn: hn.ptr, bip: bip.ptr, eps: 1e-6 },
    );
    let p = QmvP {
        w: dd.q.ptr,
        s: dd.s.ptr,
        b: dd.b.ptr,
        x: hn.ptr,
        y: dn.ptr,
        k: 8192,
        n: 256,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_plain_l32_s8", [256 / 4, 1, 1], [256, 1, 1], ((8192 + 512) * 4) as u32, &p);
    let p = QmvP {
        w: ud.q.ptr,
        s: ud.s.ptr,
        b: ud.b.ptr,
        x: dn.ptr,
        hx: hn.ptr,
        bi: bip.ptr,
        y: mixed.ptr,
        y2: inj.ptr,
        k: 256,
        n: 8192,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_hup_l16_s1", [8192 / 64, 1, 1], [256, 1, 1], ((256 + 16) * 4) as u32, &p);
    let bp = getf(&bip, 16);
    let bi_got: Vec<f32> = (0..4).map(|r| bp[r * 4..r * 4 + 4].iter().sum()).collect();
    let (m_ref, inj_ref, dn_ref, bi_ref) = hyper_ref(&hx, &nw, &down, &up, Some(&bw));
    check("hyper dn", &get16(&dn, 256), &dn_ref, 5e-3);
    check("hyper bi", &bi_got, &bi_ref, 5e-3);
    check("hyper inj", &get16(&inj, 4), &inj_ref, 2e-3);
    check("hyper mixed", &get16(&mixed, 2048), &m_ref, 1e-2);
}

#[test]
fn gemv16_variants() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(4);
    for (name, rows, n, k) in [
        ("gemv16_s8", 4, 640, 2048),
        ("gemv16_s8", 4, 1, 2048),
        ("gemv16_s2", 16, 2048, 512),
        ("gemv16_s8", 4, 8192, 2048),
    ] {
        let w = hv(&r.vec(n * k, 0.02));
        let x = hv(&r.vec(k, 1.0));
        let (wd, xd, y) = (dev16(&w), dev16(&x), DevBuf::zeroed(n * 2 + 2).unwrap());
        let p = GemvP { w: wd.ptr, x: xd.ptr, y: y.ptr, k: k as i32, n: n as i32, sig: n as i32, xrs: 0, yrs: 0 };
        run(&c, name, [n.div_ceil(rows) as u32, 1, 1], [256, 1, 1], (k * 2) as u32, &p);
        check(&format!("{name} {n}x{k}"), &get16(&y, n), &matvec(&w, &x, n, k), 3e-3);
    }
}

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
/// dense weights of a trellis matrix (rows4 layout, K bits per step): values [rows][segs * 128] (without the row scale)
fn trellis_dense(words: &[u32], rows: usize, segs: usize, kb: usize) -> Vec<f32> {
    let nw = (127 * kb + 16 + 31) / 32;
    let mut out = vec![0f32; rows * segs * 128];
    for r in 0..rows {
        for s in 0..segs {
            let wd = |w: usize| -> u64 {
                if w < nw {
                    words[(((r >> 2) * nw + w) * 4 + (r & 3)) * segs + s] as u64
                } else {
                    0
                }
            };
            for t in 0..128 {
                let bit = kb * t;
                let (w, sh) = (bit / 32, bit % 32);
                let v = ((wd(w) | (wd(w + 1) << 32)) >> sh) & 0xFFFF;
                out[r * segs * 128 + s * 128 + t] = mul1(v as u32);
            }
        }
    }
    out
}

/// fmt2 states of one tail-biting segment of n bits (the format's reference decode): state t = the 16-bit window at bit
/// p_t = floor((t + 1) n / 128) - floor(n / 128), cyclic, LSB first
fn tb_states(seg: &[u32], n: usize) -> Vec<u32> {
    let bit = |i: usize| (seg[(i % n) >> 5] >> (i % n & 31)) & 1;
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
fn trellis_bits(f: i32) -> Option<usize> {
    micrinf_engine_cuda::store::trellis_bits(f)
}
fn expert_record(r: &mut Rng, f: i32, gsign: &[i8], dsign: &[i8]) -> Rec {
    let mut b: Vec<u8> = Vec::new();
    if trellis_bits(f).is_some() || micrinf_engine_cuda::store::tb_codes(f).is_some() {
        // words per segment and the dense decode of a part (gate_up: down = false)
        let part = |down: bool| -> (usize, Box<dyn Fn(&[u32], usize, usize) -> Vec<f32>>) {
            match micrinf_engine_cuda::store::tb_codes(f) {
                Some((g, d)) => {
                    let n = micrinf_engine_cuda::store::TB_BITS[if down { d } else { g }];
                    let inst = micrinf_engine_cuda::store::part_inst(f, down);
                    (n / 32, Box::new(move |w, rows, segs| tb_dense(w, rows, segs, n, inst)))
                }
                None => {
                    let kb = trellis_bits(f).unwrap();
                    ((127 * kb + 16 + 31) / 32, Box::new(move |w, rows, segs| trellis_dense(w, rows, segs, kb)))
                }
            }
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
    match f {
        1 => {
            let mat = |rows: usize, cols: usize, b: &mut Vec<u8>, r: &mut Rng| -> Vec<f32> {
                let q: Vec<i8> = (0..rows * cols).map(|_| (r.u() % 255) as i8).collect();
                let s: Vec<f32> = (0..rows * cols / 128).map(|_| r16(0.02 / 64.0 * (0.5 + r.f()))).collect();
                b.extend(q.iter().map(|&v| v as u8));
                for v in h(&s) {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (0..rows * cols).map(|i| q[i] as f32 * s[i / 128]).collect()
            };
            let gu = mat(1024, 2048, &mut b, r);
            let dn = mat(2048, 512, &mut b, r);
            Rec { bytes: b, gu, dn }
        }
        4 => {
            let mat = |rows: usize, cols: usize, b: &mut Vec<u8>, r: &mut Rng| -> Vec<f32> {
                let q: Vec<u8> = (0..rows * cols).map(|_| (r.u() & 15) as u8).collect();
                let sm: Vec<(f32, f32)> =
                    (0..rows * cols / 64).map(|_| (r16(0.004 * (0.5 + r.f())), r16(-0.03 + 0.01 * r.n()))).collect();
                for i in 0..rows * cols / 2 {
                    b.push(q[2 * i] | (q[2 * i + 1] << 4));
                }
                for (s, m) in &sm {
                    b.extend_from_slice(&f32_to_f16(*s).to_le_bytes());
                    b.extend_from_slice(&f32_to_f16(*m).to_le_bytes());
                }
                (0..rows * cols).map(|i| q[i] as f32 * sm[i / 64].0 + sm[i / 64].1).collect()
            };
            let gu = mat(1024, 2048, &mut b, r);
            let dn = mat(2048, 512, &mut b, r);
            Rec { bytes: b, gu, dn }
        }
        _ => {
            let gu = hv(&r.vec(1024 * 2048, 0.02));
            let dn = hv(&r.vec(2048 * 512, 0.02));
            for v in h(&gu).iter().chain(h(&dn).iter()) {
                b.extend_from_slice(&v.to_le_bytes());
            }
            Rec { bytes: b, gu, dn }
        }
    }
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
fn experts_all_formats() {
    // every format: 2 (trellis 4), 3 (trellis 6), 5 (trellis 3), 6 (trellis 2), 1 (int8), 4 (int4), 0 (fp16)
    experts_decode(6, [2, 3, 5, 6, 1, 4, 0, 5], micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_fmt2_decode() {
    // fmt2: every rate code in both parts (equal rates), then mixed ones next to today's formats
    experts_decode(26, [64, 73, 82, 91, 100, 109, 118, 127], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_decode(27, [67, 84, 101, 126, 120, 2, 6, 71], micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_3inst_decode() {
    // records 192..255: every rate code in both parts (3INST at codes 0..4, mul1 at 5..7), then mixed with mul1 ones
    experts_decode(46, [192, 201, 210, 219, 228, 237, 246, 255], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_decode(47, [195, 212, 229, 238, 254, 73, 2, 201], micrinf_engine_cuda::store::Inst3::QTIP);
}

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
fn experts_prefill_grouped() {
    experts_prefill(16, [2, 3, 5, 6, 1, 4, 0, 6], micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_fmt2_prefill() {
    experts_prefill(36, [64, 73, 82, 91, 100, 109, 118, 127], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_prefill(37, [67, 84, 101, 126, 120, 2, 6, 71], micrinf_engine_cuda::store::Inst3::QTIP);
}

/// The final 3INST constants (C5) at every rate code (store.json inst3 max_rate_code 7): decode and prefill tiles.
#[test]
fn experts_3inst_c5() {
    experts_decode(48, [192, 201, 210, 219, 228, 237, 246, 255], inst3_c5());
    experts_decode(49, [195, 212, 229, 238, 254, 73, 2, 201], inst3_c5());
    experts_prefill(58, [192, 201, 210, 219, 228, 237, 246, 255], inst3_c5());
    micrinf_engine_cuda::store::set_inst3(micrinf_engine_cuda::store::Inst3::QTIP);
}

#[test]
fn experts_3inst_prefill() {
    experts_prefill(56, [192, 201, 210, 219, 228, 237, 246, 255], micrinf_engine_cuda::store::Inst3::QTIP);
    experts_prefill(57, [195, 212, 229, 238, 254, 73, 2, 201], micrinf_engine_cuda::store::Inst3::QTIP);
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
/// reconstruction in float64 (micrinf-cuda/trellis_ref.py). Set MICRINF_TEST_TRELLIS_DIR to that script's output.
#[test]
fn experts_reference_records() {
    let Ok(dir) = std::env::var("MICRINF_TEST_TRELLIS_DIR") else {
        eprintln!("MICRINF_TEST_TRELLIS_DIR not set: skipped");
        return;
    };
    let Some(c) = cuda() else { return };
    let dir = std::path::PathBuf::from(dir);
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

// ------------------------------------------------------------------------------------------------- DeltaNet
#[test]
fn deltanet_step_and_out() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(7);
    const CD: usize = 8192;
    let qkvz = hv(&r.vec(12288, 1.0));
    let ba = hv(&r.vec(64, 1.0));
    let cst = hv(&r.vec(3 * CD, 1.0));
    let cw = hv(&r.vec(CD * 4, 0.5));
    let alog = hv(&(0..32).map(|_| r.f() * 2.0 - 1.0).collect::<Vec<_>>());
    let dtb = hv(&r.vec(32, 1.0));
    let st0: Vec<f32> = r.vec(32 * 128 * 128, 0.1);
    let (qd, bd, cd, cwd, ad, dd) = (dev16(&qkvz), dev16(&ba), dev16(&cst), dev16(&cw), dev16(&alog), dev16(&dtb));
    let std = DevBuf::from_slice(&st0).unwrap();
    let o = DevBuf::zeroed(4096 * 4).unwrap();
    let ncst = DevBuf::zeroed(3 * CD * 2).unwrap();
    let p = DeltaP {
        qkvz: qd.ptr,
        ba: bd.ptr,
        cst: cd.ptr,
        cw: cwd.ptr,
        alog: ad.ptr,
        dtb: dd.ptr,
        st: std.ptr,
        o: o.ptr,
        ncst: ncst.ptr,
        eps: 1e-6,
        tab: 0,
    };
    run(&c, "delta_step", [128, 1, 1], [256, 1, 1], 0, &p);
    // reference
    let conv = |ch: usize| -> f32 {
        let a = cw[ch * 4] * cst[ch]
            + cw[ch * 4 + 1] * cst[CD + ch]
            + cw[ch * 4 + 2] * cst[2 * CD + ch]
            + cw[ch * 4 + 3] * qkvz[ch];
        silu(a)
    };
    let l2 = |v: Vec<f32>| -> Vec<f32> {
        let n = (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        v.iter().map(|x| x / n).collect()
    };
    let mut o_ref = vec![0f32; 4096];
    let mut st_ref = st0.clone();
    for hh in 0..32 {
        let hk = hh / 2;
        let q: Vec<f32> =
            l2((0..128).map(|j| conv(hk * 128 + j)).collect()).iter().map(|x| x / (128f32).sqrt()).collect();
        let k = l2((0..128).map(|j| conv(2048 + hk * 128 + j)).collect());
        let v: Vec<f32> = (0..128).map(|j| conv(4096 + hh * 128 + j)).collect();
        let beta = sig(ba[hh]);
        let xa = ba[32 + hh] + dtb[hh];
        let sp = xa.max(0.0) + (-xa.abs()).exp().ln_1p();
        let g = (-(alog[hh].exp()) * sp).exp();
        for rr in 0..128 {
            let s = &mut st_ref[(hh * 128 + rr) * 128..(hh * 128 + rr + 1) * 128];
            s.iter_mut().for_each(|x| *x *= g);
            let kv: f32 = s.iter().zip(&k).map(|(a, b)| a * b).sum();
            let delta = (v[rr] - kv) * beta;
            s.iter_mut().zip(&k).for_each(|(a, b)| *a += b * delta);
            o_ref[hh * 128 + rr] = s.iter().zip(&q).map(|(a, b)| a * b).sum();
        }
    }
    check("delta_step o", &getf(&o, 4096), &o_ref, 1e-2);
    check("delta_step state", &getf(&std, 32 * 128 * 128), &st_ref, 1e-2);
    let ncst_got = get16(&ncst, 3 * CD);
    let mut ncst_ref = vec![0f32; 3 * CD];
    for ch in 0..CD {
        ncst_ref[ch] = cst[CD + ch];
        ncst_ref[CD + ch] = cst[2 * CD + ch];
        ncst_ref[2 * CD + ch] = qkvz[ch];
    }
    check("delta_step conv state", &ncst_got, &ncst_ref, 0.0);
    // out_proj with RMSNormGated + inject
    let w = q8(&mut r, 2048, 4096, 0.05);
    let d = q8dev(&w);
    let nw = hv(&r.vec(128, 1.0));
    let hx0 = hv(&r.vec(8192, 5.0));
    let inj = hv(&[1.0, 0.5, 1.5, 0.75]);
    let (nwd, hx, ij) = (dev16(&nw), dev16(&hx0), dev16(&inj));
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        xf: o.ptr,
        x: qd.ptr,
        zoff: 8192,
        nw: nwd.ptr,
        inj: ij.ptr,
        y: hx.ptr,
        k: 4096,
        n: 2048,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_dout_l32_s2", [128, 1, 1], [256, 1, 1], ((4096 + 256) * 4) as u32, &p);
    let og = getf(&o, 4096);
    let mut xin = vec![0f32; 4096];
    for hh in 0..32 {
        let ss: f32 = og[hh * 128..(hh + 1) * 128].iter().map(|x| x * x).sum::<f32>() / 128.0;
        let rinv = 1.0 / (ss + 1e-6).sqrt();
        for j in 0..128 {
            xin[hh * 128 + j] = og[hh * 128 + j] * rinv * nw[j] * sig(qkvz[8192 + hh * 128 + j]);
        }
    }
    let y = matvec(&w.w, &xin, 2048, 4096);
    let got = get16(&hx, 8192);
    let upd: Vec<f32> = (0..8192).map(|i| got[i] - hx0[i]).collect();
    let want: Vec<f32> = (0..8192).map(|i| y[i % 2048] * inj[i / 2048]).collect();
    check("qmv8_dout (update)", &upd, &want, 2e-2);
    // gated_norm + qmv8_pre: bit-identical with qmv8_dout
    let hx2 = dev16(&hx0);
    let gx = DevBuf::zeroed(4096 * 2).unwrap();
    let gxs = DevBuf::zeroed(256 * 4).unwrap();
    let g = GnP {
        xf: o.ptr,
        z: qd.ptr,
        nw: nwd.ptr,
        x: gx.ptr,
        xsum: gxs.ptr,
        k: 4096,
        xrs: 4096,
        zrs: 12288,
        zoff: 8192,
        eps: 1e-6,
    };
    run(&c, "gated_norm", [32, 1, 1], [32, 1, 1], 0, &g);
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: gx.ptr,
        xf: gxs.ptr,
        inj: ij.ptr,
        y: hx2.ptr,
        k: 4096,
        n: 2048,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_pre_l32_s2", [128, 1, 1], [256, 1, 1], 0, &p);
    let a: Vec<u16> = hx.to_vec().unwrap();
    let b: Vec<u16> = hx2.to_vec().unwrap();
    assert_eq!(a, b, "gated_norm + qmv8_pre differs from qmv8_dout");
}

/// The FP16-weight twins of the INT8 GEMVs (`_h`, trellis-coded tensors decoded at load) and the FP16 rescoring rows
/// against an f32 reference.
#[test]
fn f16_weight_gemvs() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(17);
    let (n, k) = (1024usize, 2048usize);
    let w = hv(&r.vec(n * k, 0.05));
    let wd = dev16(&w);
    for (name, rows, staged, xk) in
        [("qmv8_direct_l32_s1_h", 32usize, false, k), ("qmv8_swiglu_l32_s1_h", 32, true, 2 * k)]
    {
        for rr in [1usize, 4] {
            let xs = hv(&r.vec(rr * xk, 1.0));
            let xd = dev16(&xs);
            let y = DevBuf::zeroed(rr * n * 2).unwrap();
            let p = QmvP {
                w: wd.ptr,
                x: xd.ptr,
                y: y.ptr,
                k: k as i32,
                n: n as i32,
                eps: 1e-6,
                xrs: xk as i32,
                yrs: n as i32,
                ..Default::default()
            };
            let smem = if staged { (rr * (k + k / 16) * 4) as u32 } else { 0 };
            let nm: &'static str = if rr == 1 {
                name
            } else {
                Box::leak(format!("{}_r{rr}_h", name.trim_end_matches("_h")).into_boxed_str())
            };
            run(&c, nm, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
            let got = get16(&y, rr * n);
            for q in 0..rr {
                // the input the kernel sees: x (direct), silu(g) * u (swiglu, fp16 roundings as the kernel's staging)
                let xin: Vec<f32> = if staged {
                    (0..k)
                        .map(|i| {
                            let (g, u) = (xs[q * xk + i], xs[q * xk + k + i]);
                            let sg = r16(1.0 / (1.0 + (-g).exp()));
                            r16(r16(g * sg) * u)
                        })
                        .collect()
                } else {
                    xs[q * xk..q * xk + k].to_vec()
                };
                let want: Vec<f32> = (0..n).map(|o| (0..k).map(|i| w[o * k + i] * xin[i]).sum()).collect();
                check(nm, &got[q * n..(q + 1) * n], &want, 3e-3);
            }
        }
    }
    // rescoring rows: logits[idx[i]] = w[idx[i]] . x
    let idx: Vec<i32> = (0..40).map(|i| ((i * 37) % n) as i32).collect();
    let x = hv(&r.vec(k, 1.0));
    let (xd, id, lg) = (dev16(&x), DevBuf::from_slice(&idx).unwrap(), DevBuf::zeroed(n * 2).unwrap());
    let p = Q8RowsP { x: xd.ptr, w: wd.ptr, s: 0, b: 0, idx: id.ptr, logits: lg.ptr, m: idx.len() as i32 };
    run(&c, "h_rows_scatter", [(idx.len() as u32).div_ceil(8), 1, 1], [256, 1, 1], 0, &p);
    let got = get16(&lg, n);
    let g: Vec<f32> = idx.iter().map(|&i| got[i as usize]).collect();
    let want: Vec<f32> = idx.iter().map(|&i| (0..k).map(|j| w[i as usize * k + j] * x[j]).sum()).collect();
    check("h_rows_scatter", &g, &want, 3e-3);
}

// ------------------------------------------------------------------------------------------------- multi-row passes
/// The R-row GEMV variants (speculative verify) must give every row exactly the one-row result.
#[test]
fn multi_row_bit_exact() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(11);
    let bits = |b: &DevBuf, n: usize| -> Vec<u16> { b.to_vec::<u16>().unwrap()[..n].to_vec() };
    // INT8 GEMVs (direct, swiglu, hup)
    for (name, rows, n, k, staged) in [
        ("qmv8_direct_l32_s1", 32, 4096, 2048, false),
        ("qmv8_direct_l32_s2", 16, 2048, 4096, false),
        ("qmv8_direct_l32_s8", 4, 256, 8192, false),
        ("qmv8_swiglu_l32_s1", 32, 2048, 512, true),
    ] {
        let w = q8(&mut r, n, k, 0.05);
        let d = q8dev(&w);
        let xk = if name.contains("swiglu") { 2 * k } else { k };
        for rr in [2usize, 3, 4] {
            let xs: Vec<f32> = hv(&r.vec(rr * xk, 1.0));
            let xd = dev16(&xs);
            let y = DevBuf::zeroed(rr * n * 2).unwrap();
            let p = QmvP {
                w: d.q.ptr,
                s: d.s.ptr,
                b: d.b.ptr,
                x: xd.ptr,
                y: y.ptr,
                k: k as i32,
                n: n as i32,
                eps: 1e-6,
                xrs: xk as i32,
                yrs: n as i32,
                ..Default::default()
            };
            let smem = if staged { (rr * (k + k / 16) * 4) as u32 } else { 0 };
            let nm: &'static str = Box::leak(format!("{name}_r{rr}").into_boxed_str());
            run(&c, nm, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
            let got = bits(&y, rr * n);
            for q in 0..rr {
                let x1 = dev16(&xs[q * xk..(q + 1) * xk]);
                let y1 = DevBuf::zeroed(n * 2).unwrap();
                let p = QmvP { x: x1.ptr, y: y1.ptr, ..p };
                run(&c, name, [(n / rows) as u32, 1, 1], [256, 1, 1], smem / rr as u32, &p);
                assert_eq!(&got[q * n..(q + 1) * n], &bits(&y1, n)[..], "{nm} row {q}");
            }
        }
    }
    // fp16 GEMV
    let (n, k) = (1024, 2048);
    let wv = hv(&r.vec(n * k, 0.05));
    let wd = dev16(&wv);
    for rr in [2usize, 4] {
        let xs = hv(&r.vec(rr * k, 1.0));
        let xd = dev16(&xs);
        let y = DevBuf::zeroed(rr * n * 2).unwrap();
        let p = GemvP {
            w: wd.ptr,
            x: xd.ptr,
            y: y.ptr,
            k: k as i32,
            n: n as i32,
            sig: n as i32,
            xrs: k as i32,
            yrs: n as i32,
        };
        let nm: &'static str = Box::leak(format!("gemv16_s8_r{rr}").into_boxed_str());
        run(&c, nm, [(n / 4) as u32, 1, 1], [256, 1, 1], (rr * k * 2) as u32, &p);
        let got = bits(&y, rr * n);
        for q in 0..rr {
            let x1 = dev16(&xs[q * k..(q + 1) * k]);
            let y1 = DevBuf::zeroed(n * 2).unwrap();
            run(
                &c,
                "gemv16_s8",
                [(n / 4) as u32, 1, 1],
                [256, 1, 1],
                (k * 2) as u32,
                &GemvP { x: x1.ptr, y: y1.ptr, ..p },
            );
            assert_eq!(&got[q * n..(q + 1) * n], &bits(&y1, n)[..], "{nm} row {q}");
        }
    }
    // 4-bit lm_head
    let n = 4096;
    let w4: Vec<u32> = (0..n * 2048 / 8).map(|_| r.u() as u32).collect();
    let s4 = hv(&(0..n * 16).map(|_| 0.01 + 0.01 * r.f()).collect::<Vec<_>>());
    let b4 = hv(&r.vec(n * 16, 0.05));
    let (w4d, s4d, b4d) = (DevBuf::from_slice(&w4).unwrap(), dev16(&s4), dev16(&b4));
    let rr = 3;
    let xs = hv(&r.vec(rr * 2048, 1.0));
    let xd = dev16(&xs);
    let y = DevBuf::zeroed(rr * n * 2).unwrap();
    let p = Qmv4P { w: w4d.ptr, s: s4d.ptr, b: b4d.ptr, x: xd.ptr, y: y.ptr, n: n as i32 };
    run(&c, "qmv4_lm_r3", [(n / 32) as u32, 1, 1], [256, 1, 1], 0, &p);
    let got = bits(&y, rr * n);
    for q in 0..rr {
        let x1 = dev16(&xs[q * 2048..(q + 1) * 2048]);
        let y1 = DevBuf::zeroed(n * 2).unwrap();
        run(&c, "qmv4_lm", [(n / 32) as u32, 1, 1], [256, 1, 1], 0, &Qmv4P { x: x1.ptr, y: y1.ptr, ..p });
        assert_eq!(&got[q * n..(q + 1) * n], &bits(&y1, n)[..], "qmv4_lm_r3 row {q}");
    }
}

// ------------------------------------------------------------------------------------------------- attention
fn rope(x: &mut [f32], pos: usize, theta: f32) {
    for d in 0..32 {
        let inv = 1.0 / (theta as f64).powf(2.0 * d as f64 / 64.0);
        let a = pos as f64 * inv;
        let (s, cs) = a.sin_cos();
        let (x1, x2) = (x[d] as f64, x[d + 32] as f64);
        x[d] = (x1 * cs - x2 * s) as f32;
        x[d + 32] = (x2 * cs + x1 * s) as f32;
    }
}
fn rmsw(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + 1e-6).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * (1.0 + b)).collect()
}

fn attention_case(c: &Cuda, q8: bool, t: usize, sparse: bool) {
    let mut r = Rng(8 + t as u64);
    let cap = 8192usize;
    let theta = 1e7f32;
    let row = if q8 { 256 + 16 } else { 512 };
    let kc = DevBuf::zeroed(2 * cap * row).unwrap();
    let vc = DevBuf::zeroed(2 * cap * row).unwrap();
    let ik = DevBuf::zeroed(cap * 256).unwrap();
    let qn = hv(&r.vec(256, 0.3));
    let kn = hv(&r.vec(256, 0.3));
    let (qnd, knd) = (dev16(&qn), dev16(&kn));
    let prm = DevBuf::zeroed(32).unwrap();
    let (qd, kvd, qkd) = (DevBuf::zeroed(16384).unwrap(), DevBuf::zeroed(2048).unwrap(), DevBuf::zeroed(1280).unwrap());
    let q = DevBuf::zeroed(16 * 256 * 2).unwrap();
    let mut keys = vec![vec![0f32; 512]; t];
    let mut vals = vec![vec![0f32; 512]; t];
    let mut last_qg = vec![];
    for pos in 0..t {
        let qg = hv(&r.vec(8192, 1.0));
        let kv = hv(&r.vec(1024, 1.0));
        let qk = hv(&r.vec(640, 1.0));
        qd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qg))).unwrap();
        kvd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&kv))).unwrap();
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, 0, 0, 0, 0, 0, 0, 0])).unwrap();
        let p = AttnPrepP {
            qg: qd.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qnd.ptr,
            kn: knd.ptr,
            prm: prm.ptr,
            q: q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(c, if q8 { "attn_prep_q8" } else { "attn_prep_f16" }, [18, 1, 1], [64, 1, 1], 0, &p);
        for j in 0..2 {
            let mut k = rmsw(&kv[j * 256..(j + 1) * 256], &kn);
            rope(&mut k, pos, theta);
            keys[pos][j * 256..(j + 1) * 256].copy_from_slice(&k);
            vals[pos][j * 256..(j + 1) * 256].copy_from_slice(&kv[512 + j * 256..512 + (j + 1) * 256]);
        }
        last_qg = qg;
    }
    let pos = t - 1;
    // query check
    let qgot = get16(&q, 4096);
    let mut qref = vec![0f32; 4096];
    for hh in 0..16 {
        let mut x = rmsw(&last_qg[hh * 512..hh * 512 + 256], &qn);
        rope(&mut x, pos, theta);
        qref[hh * 256..(hh + 1) * 256].copy_from_slice(&x);
    }
    check(&format!("attn_prep q (t {t})"), &qgot, &qref, 5e-3);
    // selection: dense = all, sparse = a pseudo-random subset of positions
    let sel: Vec<usize> = if sparse { (0..t).filter(|i| i % 3 != 1).collect() } else { (0..t).collect() };
    let toks = DevBuf::from_slice(&sel.iter().map(|&x| x as i32).collect::<Vec<_>>()).unwrap();
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, sel.len() as i32, 0, 0, 0, 0, 0, 0])).unwrap();
    let part = DevBuf::zeroed(16 * SDPA_SPLITS * 258 * 4).unwrap();
    let og = DevBuf::zeroed(8192).unwrap();
    let p = SdpaP {
        q: q.ptr,
        kc: kc.ptr,
        vc: vc.ptr,
        toks: toks.ptr,
        prm: prm.ptr,
        part: part.ptr,
        scale: 1.0 / 16.0,
        cap: cap as i32,
        tab: 0,
    };
    let name = match (q8, sparse) {
        (false, false) => "sdpa_part_f16",
        (false, true) => "sdpa_part_f16_sparse",
        (true, false) => "sdpa_part_q8",
        (true, true) => "sdpa_part_q8_sparse",
    };
    run(c, name, [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &p);
    run(c, "sdpa_combine", [16, 1, 1], [256, 1, 1], 0, &SdpaCombP { part: part.ptr, qg: qd.ptr, og: og.ptr });
    let mut oref = vec![0f32; 4096];
    for hh in 0..16 {
        let j = hh / 8;
        let qv = &qref[hh * 256..(hh + 1) * 256];
        let sc: Vec<f64> = sel
            .iter()
            .map(|&i| {
                qv.iter().zip(&keys[i][j * 256..(j + 1) * 256]).map(|(a, b)| (*a * *b) as f64).sum::<f64>() / 16.0
            })
            .collect();
        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..256 {
            let o: f64 = sel.iter().zip(&e).map(|(&i, w)| w * vals[i][j * 256 + d] as f64).sum::<f64>() / z;
            oref[hh * 256 + d] = o as f32 * sig(last_qg[hh * 512 + 256 + d]);
        }
    }
    let tol = if q8 { 3e-2 } else { 5e-3 };
    check(&format!("{name} (t {t})"), &get16(&og, 4096), &oref, tol);
}

#[test]
fn attention_prep_sdpa() {
    let Some(c) = cuda() else { return };
    for q8 in [false, true] {
        for t in [1, 7, 300] {
            attention_case(&c, q8, t, false);
        }
        attention_case(&c, q8, 300, true);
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

// ------------------------------------------------------------------------------------------------- PLE, rms
#[test]
fn ple_kernels() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(10);
    let x = hv(&r.vec(8192, 3.0));
    let w = hv(&r.vec(8192, 0.2));
    let (xd, wd, y) = (dev16(&x), dev16(&w), DevBuf::zeroed(16384).unwrap());
    run(
        &c,
        "rms_rows",
        [4, 1, 1],
        [256, 1, 1],
        0,
        &RmsP { x: xd.ptr, w: wd.ptr, y: y.ptr, axis: 2048, wmod: 4, eps: 1e-6 },
    );
    let want: Vec<f32> =
        (0..4).flat_map(|s| rmsw(&x[s * 2048..(s + 1) * 2048], &w[s * 2048..(s + 1) * 2048])).collect();
    check("rms_rows", &get16(&y, 8192), &want, 3e-3);
    let kn = hv(&r.vec(8192, 1.0));
    let qn = hv(&r.vec(8192, 1.0));
    let val = hv(&r.vec(2048, 1.0));
    let (knd, qnd, vd, gv) = (dev16(&kn), dev16(&qn), dev16(&val), DevBuf::zeroed(16384).unwrap());
    run(
        &c,
        "ple_gate",
        [4, 1, 1],
        [512, 1, 1],
        0,
        &PleGateP { kn: knd.ptr, qn: qnd.ptr, val: vd.ptr, gv: gv.ptr, sq: (2048f32).sqrt() },
    );
    let mut want = vec![0f32; 8192];
    for s in 0..4 {
        let g: f32 = (0..2048).map(|i| kn[s * 2048 + i] * qn[s * 2048 + i]).sum::<f32>() / (2048f32).sqrt();
        let g = g.abs().max(1e-6).sqrt() * g.signum();
        for i in 0..2048 {
            want[s * 2048 + i] = sig(g) * val[i];
        }
    }
    check("ple_gate", &get16(&gv, 8192), &want, 3e-3);
    let st = hv(&r.vec(9 * 8192, 1.0));
    let gvn = hv(&r.vec(8192, 1.0));
    let cw = hv(&r.vec(8192 * 4, 0.5));
    let hx0 = hv(&r.vec(8192, 2.0));
    let (sd, gnd, cwd, hx, nst) =
        (dev16(&st), dev16(&gvn), dev16(&cw), dev16(&hx0), DevBuf::zeroed(9 * 8192 * 2).unwrap());
    let gvv = get16(&gv, 8192);
    run(
        &c,
        "ple_conv",
        [32, 1, 1],
        [256, 1, 1],
        0,
        &PleConvP { st: sd.ptr, gvn: gnd.ptr, gv: gv.ptr, cw: cwd.ptr, hx: hx.ptr, tab: 0, nst: nst.ptr },
    );
    let want: Vec<f32> = (0..8192)
        .map(|ch| {
            let a = cw[ch * 4] * st[ch]
                + cw[ch * 4 + 1] * st[3 * 8192 + ch]
                + cw[ch * 4 + 2] * st[6 * 8192 + ch]
                + cw[ch * 4 + 3] * gvn[ch];
            gvv[ch] + silu(a)
        })
        .collect();
    let got = get16(&hx, 8192);
    check("ple_conv (update)", &(0..8192).map(|i| got[i] - hx0[i]).collect::<Vec<_>>(), &want, 1e-2);
    let ns = get16(&nst, 9 * 8192);
    assert!(
        (0..8 * 8192).all(|i| ns[i] == st[i + 8192]) && (0..8192).all(|i| ns[8 * 8192 + i] == gvn[i]),
        "ple_conv state shift"
    );
}

// ------------------------------------------------------------------------------------------------- lm_head
#[test]
fn lm_head_two_stage() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(11);
    let (v, k) = (2048 * 5 + 100, 2048);
    let w8 = q8(&mut r, v, k, 0.05);
    let d8 = q8dev(&w8);
    let groups = v * k / 128;
    let (q4, s4, b4) =
        (DevBuf::zeroed(v * k / 2).unwrap(), DevBuf::zeroed(groups * 2).unwrap(), DevBuf::zeroed(groups * 2).unwrap());
    let p =
        Lm4P { w8: d8.q.ptr, s8: d8.s.ptr, b8: d8.b.ptr, q4: q4.ptr, s4: s4.ptr, b4: b4.ptr, groups: groups as i32 };
    run(&c, "lm4_build", [(groups as u32).div_ceil(8), 1, 1], [256, 1, 1], 0, &p);
    // dequantize lm4 on the CPU: must approximate w8 within half a 4-bit step
    let q4h: Vec<u8> = q4.to_vec().unwrap();
    let (s4h, b4h) = (get16(&s4, groups), get16(&b4, groups));
    let w4: Vec<f32> =
        (0..v * k).map(|i| ((q4h[i / 2] >> (4 * (i % 2))) & 15) as f32 * s4h[i / 128] + b4h[i / 128]).collect();
    let maxerr = (0..v * k).map(|i| (w4[i] - w8.w[i]).abs() / s4h[i / 128].abs().max(1e-9)).fold(0f32, f32::max);
    eprintln!("lm4 max error {maxerr:.3} steps");
    assert!(maxerr < 1.1, "lm4 quantization error {maxerr} steps");
    let x = hv(&r.vec(k, 1.0));
    let nb = v.div_ceil(2048);
    let (xd, logits) = (dev16(&x), DevBuf::zeroed(nb * 2048 * 2).unwrap());
    run(
        &c,
        "qmv4_lm",
        [v.div_ceil(32) as u32, 1, 1],
        [256, 1, 1],
        0,
        &Qmv4P { w: q4.ptr, s: s4.ptr, b: b4.ptr, x: xd.ptr, y: logits.ptr, n: v as i32 },
    );
    let approx_ref = matvec(&w4, &x, v, k);
    check("qmv4_lm", &get16(&logits, v), &approx_ref, 5e-3);
    // penalty: P = 2 on a few tokens; candidates, exact rows, argmax
    let mut pen = vec![0u32; 8 + v.div_ceil(32)];
    pen[0] = 2.0f32.to_bits();
    pen[1..8].fill(u32::MAX);
    let exact = matvec(&w8.w, &x, v, k);
    let best = (0..v).max_by(|&a, &b| exact[a].total_cmp(&exact[b])).unwrap();
    for &t in &[best, 7, 4000] {
        pen[8 + t / 32] |= 1 << (t % 32);
    }
    let (pd, cand) = (DevBuf::from_slice(&pen).unwrap(), DevBuf::zeroed(nb * 64 * 4).unwrap());
    // script-switch penalty off (B = 0)
    let scr = DevBuf::zeroed((9 + v.div_ceil(32)) * 4).unwrap();
    // banned tokens and DRY penalty off
    let gd = DevBuf::zeroed((GD_HEAD + v.div_ceil(32)) * 4).unwrap();
    run(
        &c,
        "pen_topk",
        [nb as u32, 1, 1],
        [256, 1, 1],
        0,
        &PenTopkP {
            approx: logits.ptr,
            pen: pd.ptr,
            scr: scr.ptr,
            gd: gd.ptr,
            cand: cand.ptr,
            v: v as i32,
            ..Default::default()
        },
    );
    let m = nb * 64;
    run(
        &c,
        "q8_rows_scatter",
        [m.div_ceil(8) as u32, 1, 1],
        [256, 1, 1],
        0,
        &Q8RowsP { x: xd.ptr, w: d8.q.ptr, s: d8.s.ptr, b: d8.b.ptr, idx: cand.ptr, logits: logits.ptr, m: m as i32 },
    );
    let vmap: Vec<i32> = (0..v as i32).map(|i| i + 1000).collect();
    let (vm, out) = (DevBuf::from_slice(&vmap).unwrap(), DevBuf::zeroed(16).unwrap());
    run(
        &c,
        "pen_argmax",
        [1, 1, 1],
        [1024, 1, 1],
        0,
        &PenArgmaxP {
            vmap: vm.ptr,
            pen: pd.ptr,
            scr: scr.ptr,
            gd: gd.ptr,
            logits: logits.ptr,
            out: out.ptr,
            v: v as i32,
            vp: v as i32,
            ..Default::default()
        },
    );
    let pexact: Vec<f32> =
        (0..v).map(|i| exact[i] - if (pen[8 + i / 32] >> (i % 32)) & 1 == 1 { 2.0 } else { 0.0 }).collect();
    let want = (0..v).max_by(|&a, &b| pexact[a].total_cmp(&pexact[b]).then(b.cmp(&a))).unwrap();
    let o: Vec<i32> = out.to_vec().unwrap();
    let final_l = get16(&logits, v);
    eprintln!("argmax {} (want {want}), logit {} vs exact {}", o[0], final_l[o[0] as usize], pexact[want]);
    assert_eq!(o[0] as usize, want, "penalized argmax");
    assert_eq!(o[1], vmap[want]);
    // candidates hold exact values
    let cands: Vec<i32> = cand.to_vec().unwrap();
    let ce: Vec<f32> = cands.iter().map(|&i| final_l[i as usize]).collect();
    let cr: Vec<f32> = cands.iter().map(|&i| pexact[i as usize]).collect();
    check("exact candidate rows", &ce, &cr, 3e-3);
}

// ------------------------------------------------------------------------------------------------- script-switch penalty
// pen_topk / pen_argmax with the script-switch penalty (micrinf-engine engine/script.rs): B on the Latin-bitmap entries
// of the flagged rows, alone and with the presence penalty (bitmap + verify drafts), against a CPU reference of the
// whole two-stage head: candidate sets per block, final logits bit for bit, the pick, and the top-k of the full exact
// penalized vector (the two-stage head stays exact). B = 0 is bit-identical to the presence-only path.
const SV: usize = 2048 * 5 + 100;
const SR: usize = 3;

struct ScriptCase {
    /// exact (INT8 stage) and approximate (4-bit stage) logits per row, fp16 bits
    exact: Vec<u16>,
    approx: Vec<u16>,
    /// presence penalty P, the generated-token bitmap and the verify drafts (row m penalizes drafts[..m])
    p: f32,
    gen: Vec<bool>,
    drafts: Vec<u32>,
    /// script-switch penalty B, the Latin-initial bitmap and the row flags
    b: f32,
    latin: Vec<bool>,
    flags: [bool; SR],
}

/// Background exact logits ~ U(-4, 4), approximate = exact + U(-0.01, 0.01); 300 high tokens per row at distinct values
/// 5 + 0.05 j, half of them packed into block 2 (two thirds of that block Latin), the rest spread out.
fn script_case(seed: u64, p: f32, b: f32) -> ScriptCase {
    let mut r = Rng(seed);
    let (mut exact, mut approx) = (vec![0u16; SR * SV], vec![0u16; SR * SV]);
    for m in 0..SR {
        let mut vals: Vec<f32> = (0..SV).map(|_| r.f() * 8.0 - 4.0).collect();
        for j in 0..300 {
            let t = if j < 150 { 2 * 2048 + 13 * j } else { (r.u() as usize) % SV };
            vals[t] = 5.0 + 0.05 * ((j * 7 + m * 31) % 300) as f32;
        }
        for t in 0..SV {
            let e = f32_to_f16(vals[t]);
            exact[m * SV + t] = e;
            approx[m * SV + t] = f32_to_f16(f16_to_f32(e) + (r.f() - 0.5) * 0.02);
        }
    }
    let row0 = |t: usize| f16_to_f32(exact[t]);
    let mut top: Vec<usize> = (0..SV).collect();
    top.sort_by(|&a, &b| row0(b).total_cmp(&row0(a)));
    let mut gen = vec![false; SV];
    for &t in top.iter().step_by(3).take(20) {
        gen[t] = true;
    }
    let drafts = vec![top[1] as u32, top[4] as u32];
    let latin = (0..SV).map(|t| if (2 * 2048..3 * 2048).contains(&t) { t % 3 != 0 } else { r.u() % 4 == 0 }).collect();
    ScriptCase { exact, approx, p, gen, drafts, b, latin, flags: [true, false, true] }
}

/// the shift of entry t in row m: P if presence-penalized, + B if Latin in a flagged row (the kernels' order)
fn script_amount(c: &ScriptCase, m: usize, t: usize) -> f32 {
    let mut s = 0.0f32;
    if c.p != 0.0 && (c.gen[t] || c.drafts[..m.min(c.drafts.len())].contains(&(t as u32))) {
        s = c.p;
    }
    if c.b != 0.0 && c.flags[m] && c.latin[t] {
        s += c.b;
    }
    s
}

fn script_shift(c: &ScriptCase, m: usize, t: usize, h: u16) -> u16 {
    let s = script_amount(c, m, t);
    if s == 0.0 {
        h
    } else {
        f32_to_f16(f16_to_f32(h) - s)
    }
}

/// pen / scr words of a case
fn script_words(c: &ScriptCase) -> (Vec<u32>, Vec<u32>) {
    let w = SV.div_ceil(32);
    let mut pen = vec![0u32; 8 + w];
    pen[0] = c.p.to_bits();
    pen[1..8].fill(u32::MAX);
    for (e, &d) in c.drafts.iter().enumerate() {
        pen[1 + e] = d;
    }
    for t in 0..SV {
        if c.gen[t] {
            pen[8 + t / 32] |= 1 << (t % 32);
        }
    }
    let mut scr = vec![0u32; 9 + w];
    scr[0] = c.b.to_bits();
    for (m, &f) in c.flags.iter().enumerate() {
        scr[1 + m] = f as u32;
    }
    for t in 0..SV {
        if c.latin[t] {
            scr[9 + t / 32] |= 1 << (t % 32);
        }
    }
    (pen, scr)
}

/// The two-stage head on the GPU: pen_topk on the approximate logits, the exact values of the candidates written in
/// (what q8_rows_scatter does), pen_argmax. Returns (candidates per row and block, final logits, out).
fn script_gpu(c: &Cuda, k: &ScriptCase, pen: &[u32], scr: &[u32]) -> (Vec<i32>, Vec<u16>, Vec<i32>) {
    guard_gpu(c, &k.approx, &k.exact, pen, scr, &vec![0u32; GD_HEAD + SV.div_ceil(32)])
}

/// As `script_gpu` with the guard words `gd` (banned tokens, DRY lists).
fn guard_gpu(
    c: &Cuda,
    approx: &[u16],
    exact: &[u16],
    pen: &[u32],
    scr: &[u32],
    gd: &[u32],
) -> (Vec<i32>, Vec<u16>, Vec<i32>) {
    let nb = SV.div_ceil(2048);
    let (pd, sd, gdd) =
        (DevBuf::from_slice(pen).unwrap(), DevBuf::from_slice(scr).unwrap(), DevBuf::from_slice(gd).unwrap());
    let logits = DevBuf::from_slice(approx).unwrap();
    let cand = DevBuf::zeroed(SR * nb * 64 * 4).unwrap();
    let p = PenTopkP {
        approx: logits.ptr,
        pen: pd.ptr,
        scr: sd.ptr,
        gd: gdd.ptr,
        cand: cand.ptr,
        v: SV as i32,
        ..Default::default()
    };
    run(c, "pen_topk", [nb as u32, SR as u32, 1], [256, 1, 1], 0, &p);
    let cv: Vec<i32> = cand.to_vec().unwrap();
    let mut l = approx.to_vec();
    for m in 0..SR {
        for &i in &cv[m * nb * 64..(m + 1) * nb * 64] {
            l[m * SV + i as usize] = exact[m * SV + i as usize];
        }
    }
    let logits = DevBuf::from_slice(&l).unwrap();
    let vmap: Vec<i32> = (0..SV as i32).map(|i| i + 7).collect();
    let (vm, out) = (DevBuf::from_slice(&vmap).unwrap(), DevBuf::zeroed(SR * 8).unwrap());
    let p = PenArgmaxP {
        vmap: vm.ptr,
        pen: pd.ptr,
        scr: sd.ptr,
        gd: gdd.ptr,
        logits: logits.ptr,
        out: out.ptr,
        v: SV as i32,
        vp: SV as i32,
        ..Default::default()
    };
    run(c, "pen_argmax", [1, SR as u32, 1], [1024, 1, 1], 0, &p);
    let fin: Vec<u16> = logits.to_vec().unwrap();
    (cv, fin[..SR * SV].to_vec(), out.to_vec::<i32>().unwrap()[..2 * SR].to_vec())
}

/// fp16 order of the stage-1 keys
fn ord16(h: u16) -> u32 {
    (if h & 0x8000 != 0 { !h } else { h | 0x8000 }) as u32
}

fn topk16(v: &[u16], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..v.len()).collect();
    i.sort_by(|&a, &b| f16_to_f32(v[b]).total_cmp(&f16_to_f32(v[a])).then(a.cmp(&b)));
    i.truncate(k);
    i
}

#[test]
fn script_penalty_two_stage() {
    let Some(c) = cuda() else { return };
    let nb = SV.div_ceil(2048);
    for (seed, p, b) in [(31u64, 0.0f32, 2.0f32), (32, 1.5, 2.0), (33, 0.0, 3.0078125)] {
        let k = script_case(seed, p, b);
        let (pen, scr) = script_words(&k);
        let (cv, fin, out) = script_gpu(&c, &k, &pen, &scr);
        let mut moved = 0;
        for m in 0..SR {
            // stage 1: per block, the 64 largest shifted approximate keys
            let mut cands = std::collections::HashSet::new();
            for blk in 0..nb {
                let mut keys: Vec<(u32, usize)> = (blk * 2048..((blk + 1) * 2048).min(SV))
                    .map(|t| {
                        (
                            (ord16(script_shift(&k, m, t, k.approx[m * SV + t])) << 16)
                                | (0xFFFF - (t - blk * 2048) as u32),
                            t,
                        )
                    })
                    .collect();
                keys.sort_by(|a, b| b.0.cmp(&a.0));
                let want: std::collections::HashSet<usize> = keys[..64].iter().map(|x| x.1).collect();
                let got: std::collections::HashSet<usize> =
                    cv[(m * nb + blk) * 64..(m * nb + blk + 1) * 64].iter().map(|&i| i as usize).collect();
                assert_eq!(got, want, "seed {seed} row {m} block {blk}: candidates");
                cands.extend(want);
            }
            // final logits, bit for bit: exact rows for the candidates, approximate elsewhere, shifted in place
            let want: Vec<u16> = (0..SV)
                .map(|t| {
                    script_shift(&k, m, t, if cands.contains(&t) { k.exact[m * SV + t] } else { k.approx[m * SV + t] })
                })
                .collect();
            let bad = (0..SV).filter(|&t| fin[m * SV + t] != want[t]).count();
            assert_eq!(bad, 0, "seed {seed} row {m}: {bad} final logits differ");
            // the pick: the first index of the maximum
            let pick = (0..SV).fold(0usize, |bi, t| if f16_to_f32(want[t]) > f16_to_f32(want[bi]) { t } else { bi });
            assert_eq!((out[2 * m] as usize, out[2 * m + 1]), (pick, pick as i32 + 7), "seed {seed} row {m}: pick");
            // the top-k of the full exact penalized vector, with exact values
            let full: Vec<u16> = (0..SV).map(|t| script_shift(&k, m, t, k.exact[m * SV + t])).collect();
            let row = &fin[m * SV..(m + 1) * SV];
            for kk in [1usize, 20, 40] {
                let w = topk16(&full, kk);
                assert_eq!(topk16(row, kk), w, "seed {seed} row {m}: top-{kk}");
                assert!(w.iter().all(|&t| row[t] == full[t]), "seed {seed} row {m}: top-{kk} not exact");
            }
            // flagged rows: the penalty changes the top 40 (unflagged rows were checked above with no Latin shift)
            if k.flags[m] && topk16(&k.exact[m * SV..(m + 1) * SV], 40) != topk16(&full, 40) {
                moved += 1;
            }
        }
        assert!(moved > 0, "seed {seed}: the script penalty never changed a top-40");
        eprintln!("script B {b} (P {p}): candidates, final logits, pick and top-1/20/40 match the CPU reference");
    }
}

#[test]
fn script_penalty_zero_is_bit_identical() {
    let Some(c) = cuda() else { return };
    for p in [0.0f32, 1.5] {
        // B = 0 with every row flagged and every entry Latin vs an all-zero script buffer
        let mut k = script_case(41, p, 0.0);
        k.flags = [true; SR];
        k.latin = vec![true; SV];
        let (pen, scr) = script_words(&k);
        let a = script_gpu(&c, &k, &pen, &scr);
        let b = script_gpu(&c, &k, &pen, &vec![0u32; scr.len()]);
        let sets = |cv: &[i32]| {
            cv.chunks(64).map(|x| x.iter().copied().collect::<std::collections::BTreeSet<_>>()).collect::<Vec<_>>()
        };
        assert_eq!(sets(&a.0), sets(&b.0), "P {p}: candidates");
        assert_eq!((a.1 == b.1, &a.2), (true, &b.2), "P {p}: final logits / pick");
        if p == 0.0 {
            // nothing penalized: the final logits are the unshifted two-stage values
            assert!(a.1.iter().enumerate().all(|(i, &x)| x == k.exact[i] || x == k.approx[i]));
        }
    }
}

// ------------------------------------------------------------------------------------------------- banned tokens, DRY
// pen_topk / pen_argmax with the guard words (engine_guard.rs): banned tokens (bitmap, the once token in flagged rows)
// and per-row DRY lists (vocabulary-A index, amount), alone and with the presence and script-switch penalties, against
// a CPU reference of the whole two-stage head: candidate sets per block (banned entries ranked last), final logits bit
// for bit (banned: -inf), the pick and the top-k of the full exact penalized vector. Guard words off are bit-identical
// to the path without them.
const GD_HEAD: usize = 275;
const GD_ONCE_ROWS: usize = 2;
const GD_DRY: usize = 10;
const GD_DRY_N: usize = 11;
const GD_DRY_E: usize = 19;

struct GuardCase {
    k: ScriptCase,
    ban_on: bool,
    ban: Vec<bool>,
    once: Option<usize>,
    once_rows: [bool; SR],
    dry_on: bool,
    /// per row: (vocabulary-A index, amount), in list order
    dry: Vec<Vec<(usize, f32)>>,
}

/// DRY lists: row 0 the row's top tokens (block 2 among them) and tokens sharing a thread of a block / of the final
/// argmax, row 1 a full list of 16, row 2 empty; amounts as repeat.rs makes them (0.8 * 1.75^n, clamped at 30).
fn guard_case(seed: u64, p: f32, b: f32, ban_on: bool, dry_on: bool) -> GuardCase {
    let k = script_case(seed, p, b);
    let mut r = Rng(seed ^ 0x5eed);
    let amt = |n: i32| (0.8f32 * 1.75f32.powi(n)).min(30.0);
    let mut dry = Vec::new();
    for m in 0..SR {
        let row = |t: usize| f16_to_f32(k.exact[m * SV + t]);
        let mut top: Vec<usize> = (0..SV).collect();
        top.sort_by(|&a, &b| row(b).total_cmp(&row(a)));
        let list: Vec<(usize, f32)> = match m {
            // the top 3, two entries in one thread of block 2 (same index mod 256), two in one thread of the argmax
            // (same index mod 1024), a token past the high ones
            0 => vec![
                (top[0], amt(0)),
                (top[1], amt(3)),
                (top[2], 30.0),
                (2 * 2048 + 5, amt(1)),
                (2 * 2048 + 5 + 256, amt(2)),
                (3 * 1024 + 17, amt(4)),
                (5 * 1024 + 17, amt(5)),
                (SV - 1, amt(0)),
            ],
            1 => (0..16).map(|j| (top[j * 3 + (r.u() as usize % 3)], amt((j % 7) as i32))).collect(),
            _ => vec![],
        };
        let mut seen = std::collections::HashSet::new();
        dry.push(list.into_iter().filter(|x| seen.insert(x.0)).collect());
    }
    let row0 = |t: usize| f16_to_f32(k.exact[t]);
    let mut top: Vec<usize> = (0..SV).collect();
    top.sort_by(|&a, &b| row0(b).total_cmp(&row0(a)));
    // banned: the top token of row 0, a few high ones, every 7th token of block 4; the once token: row 0's second
    let mut ban = vec![false; SV];
    ban[top[0]] = true;
    for &t in &top[5..9] {
        ban[t] = true;
    }
    for t in (4 * 2048..SV).step_by(7) {
        ban[t] = true;
    }
    GuardCase { k, ban_on, ban, once: Some(top[1]), once_rows: [false, true, true], dry_on, dry }
}

fn guard_words(g: &GuardCase) -> Vec<u32> {
    let w = SV.div_ceil(32);
    let mut gd = vec![0u32; GD_HEAD + w];
    gd[0] = g.ban_on as u32;
    gd[1] = g.once.map_or(u32::MAX, |t| t as u32);
    for (m, &f) in g.once_rows.iter().enumerate() {
        gd[GD_ONCE_ROWS + m] = f as u32;
    }
    gd[GD_DRY] = g.dry_on as u32;
    for (m, list) in g.dry.iter().enumerate() {
        gd[GD_DRY_N + m] = list.len() as u32;
        for (e, &(t, a)) in list.iter().enumerate() {
            gd[GD_DRY_E + 32 * m + 2 * e] = t as u32;
            gd[GD_DRY_E + 32 * m + 2 * e + 1] = a.to_bits();
        }
    }
    for t in 0..SV {
        if g.ban[t] {
            gd[GD_HEAD + t / 32] |= 1 << (t % 32);
        }
    }
    gd
}

fn guard_banned(g: &GuardCase, m: usize, t: usize) -> bool {
    g.ban_on && (g.ban[t] || (g.once == Some(t) && g.once_rows[m]))
}

/// the shift of entry t in row m: P, B as script_amount, then the DRY amount (the kernels' order)
fn guard_shift(g: &GuardCase, m: usize, t: usize, h: u16) -> u16 {
    let mut s = script_amount(&g.k, m, t);
    if g.dry_on {
        if let Some(&(_, a)) = g.dry[m].iter().find(|x| x.0 == t) {
            s += a;
        }
    }
    if s == 0.0 {
        h
    } else {
        f32_to_f16(f16_to_f32(h) - s)
    }
}

/// final value of entry t in row m (banned: -inf)
fn guard_final(g: &GuardCase, m: usize, t: usize, h: u16) -> u16 {
    if guard_banned(g, m, t) {
        0xFC00
    } else {
        guard_shift(g, m, t, h)
    }
}

#[test]
fn guard_two_stage() {
    let Some(c) = cuda() else { return };
    let nb = SV.div_ceil(2048);
    for (seed, p, b, ban_on, dry_on) in [
        (51u64, 0.0f32, 0.0f32, false, true),
        (52, 1.5, 2.0, true, true),
        (53, 0.0, 0.0, true, false),
        (54, 1.5, 0.0, false, true),
    ] {
        let g = guard_case(seed, p, b, ban_on, dry_on);
        let (pen, scr) = script_words(&g.k);
        let gd = guard_words(&g);
        let (cv, fin, out) = guard_gpu(&c, &g.k.approx, &g.k.exact, &pen, &scr, &gd);
        let mut changed = 0;
        for m in 0..SR {
            let mut cands = std::collections::HashSet::new();
            for blk in 0..nb {
                let key = |t: usize| {
                    let li = (0xFFFF - (t - blk * 2048)) as u32;
                    if guard_banned(&g, m, t) {
                        li
                    } else {
                        (ord16(guard_shift(&g, m, t, g.k.approx[m * SV + t])) << 16) | li
                    }
                };
                let mut keys: Vec<(u32, usize)> =
                    (blk * 2048..((blk + 1) * 2048).min(SV)).map(|t| (key(t), t)).collect();
                keys.sort_by(|a, b| b.0.cmp(&a.0));
                let want: std::collections::HashSet<usize> = keys[..64].iter().map(|x| x.1).collect();
                let got: std::collections::HashSet<usize> =
                    cv[(m * nb + blk) * 64..(m * nb + blk + 1) * 64].iter().map(|&i| i as usize).collect();
                assert_eq!(got, want, "seed {seed} row {m} block {blk}: candidates");
                cands.extend(want);
            }
            let want: Vec<u16> = (0..SV)
                .map(|t| {
                    guard_final(
                        &g,
                        m,
                        t,
                        if cands.contains(&t) { g.k.exact[m * SV + t] } else { g.k.approx[m * SV + t] },
                    )
                })
                .collect();
            let bad: Vec<usize> = (0..SV).filter(|&t| fin[m * SV + t] != want[t]).collect();
            assert!(
                bad.is_empty(),
                "seed {seed} row {m}: {} final logits differ, e.g. {:?}",
                bad.len(),
                &bad[..bad.len().min(5)]
            );
            let pick = (0..SV).fold(0usize, |bi, t| if f16_to_f32(want[t]) > f16_to_f32(want[bi]) { t } else { bi });
            assert_eq!((out[2 * m] as usize, out[2 * m + 1]), (pick, pick as i32 + 7), "seed {seed} row {m}: pick");
            assert!(!guard_banned(&g, m, pick), "seed {seed} row {m}: a banned pick");
            let full: Vec<u16> = (0..SV).map(|t| guard_final(&g, m, t, g.k.exact[m * SV + t])).collect();
            let row = &fin[m * SV..(m + 1) * SV];
            for kk in [1usize, 20, 40] {
                let w = topk16(&full, kk);
                assert_eq!(topk16(row, kk), w, "seed {seed} row {m}: top-{kk}");
                assert!(w.iter().all(|&t| row[t] == full[t]), "seed {seed} row {m}: top-{kk} not exact");
            }
            let plain: Vec<u16> = (0..SV).map(|t| script_shift(&g.k, m, t, g.k.exact[m * SV + t])).collect();
            if topk16(&plain, 40) != topk16(&full, 40) {
                changed += 1;
            }
        }
        assert!(changed > 0, "seed {seed}: the guard never changed a top-40");
        eprintln!("guard (P {p}, B {b}, ban {ban_on}, DRY {dry_on}): candidates, final logits, pick and top-1/20/40 match the CPU reference");
    }
}

#[test]
fn guard_off_is_bit_identical() {
    let Some(c) = cuda() else { return };
    for (p, b) in [(0.0f32, 0.0f32), (1.5, 0.0), (0.0, 2.0), (1.5, 2.0)] {
        // ban and DRY flags off with every other word filled vs an all-zero guard buffer
        let g = guard_case(61, p, b, false, false);
        let (pen, scr) = script_words(&g.k);
        let mut gd = guard_words(&g);
        for m in 0..SR {
            gd[GD_DRY_N + m] = 16;
        }
        let a = guard_gpu(&c, &g.k.approx, &g.k.exact, &pen, &scr, &gd);
        let z = guard_gpu(&c, &g.k.approx, &g.k.exact, &pen, &scr, &vec![0u32; gd.len()]);
        let sets = |cv: &[i32]| {
            cv.chunks(64).map(|x| x.iter().copied().collect::<std::collections::BTreeSet<_>>()).collect::<Vec<_>>()
        };
        assert_eq!(sets(&a.0), sets(&z.0), "P {p} B {b}: candidates");
        assert_eq!((a.1 == z.1, &a.2), (true, &z.2), "P {p} B {b}: final logits / pick");
        // DRY on with empty lists, ban on with an empty bitmap and no once token: also unchanged
        let mut e = vec![0u32; gd.len()];
        e[0] = 1;
        e[1] = u32::MAX;
        e[GD_ONCE_ROWS..GD_ONCE_ROWS + SR].fill(1);
        e[GD_DRY] = 1;
        let o = guard_gpu(&c, &g.k.approx, &g.k.exact, &pen, &scr, &e);
        assert_eq!((sets(&o.0) == sets(&z.0), o.1 == z.1, &o.2), (true, true, &z.2), "P {p} B {b}: on but empty");
    }
}

// ------------------------------------------------------------------------------------------------- QSA indexer
#[test]
fn indexer_kernels() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(12);
    let theta = 1e7f32;
    // query: 4 heads of 128 from qk, rms(q_layernorm) + rope at pos
    let qk = hv(&r.vec(640, 1.0));
    let qw = hv(&r.vec(128, 0.3));
    let pos = 5000usize;
    let (qkd, qwd, iq) = (dev16(&qk), dev16(&qw), DevBuf::zeroed(1024).unwrap());
    let prm = DevBuf::from_slice(&[pos as i32, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    run(
        &c,
        "idx_q",
        [4, 1, 1],
        [32, 1, 1],
        0,
        &IdxQP { qk: qkd.ptr, w: qwd.ptr, prm: prm.ptr, iq: iq.ptr, rb: theta.log2(), eps: 1e-6 },
    );
    let mut want = vec![0f32; 512];
    for hh in 0..4 {
        let mut x = rmsw(&qk[hh * 128..(hh + 1) * 128], &qw);
        rope(&mut x, pos, theta);
        want[hh * 128..(hh + 1) * 128].copy_from_slice(&x);
    }
    check("idx_q", &get16(&iq, 512), &want, 5e-3);
    // group key of group g: mean of 4 keys, rms(k_layernorm), rope at 4 g
    let ng = 3000usize;
    let ikv = hv(&r.vec(4 * ng * 128, 1.0));
    let kw = hv(&r.vec(128, 0.3));
    let (ikd, kwd, kg) = (dev16(&ikv), dev16(&kw), DevBuf::zeroed(ng * 256).unwrap());
    let g = 1234usize;
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[0i32, 0, g as i32, 0, 0, 0, 0, 0])).unwrap();
    run(
        &c,
        "idx_group_key",
        [1, 1, 1],
        [32, 1, 1],
        0,
        &IdxGroupP { ik: ikd.ptr, w: kwd.ptr, prm: prm.ptr, kg: kg.ptr, theta, eps: 1e-6, tab: 0 },
    );
    let mean: Vec<f32> = (0..128).map(|d| (0..4).map(|rr| ikv[(g * 4 + rr) * 128 + d]).sum::<f32>() / 4.0).collect();
    let mut kref = rmsw(&mean, &kw);
    rope(&mut kref, 4 * g, theta);
    let kgot = get16(&kg, ng * 128);
    check("idx_group_key", &kgot[g * 128..(g + 1) * 128], &kref, 5e-3);
    // scores of ng groups (random keys) and the top 512
    let kgs = hv(&r.vec(ng * 128, 1.0));
    let kgd = dev16(&kgs);
    let t_ = ng * 4 + 3;
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[0i32, 0, 0, ng as i32, t_ as i32, 0, 0, 0])).unwrap();
    let sc = DevBuf::zeroed(ng * 4).unwrap();
    run(
        &c,
        "idx_score",
        [ng.div_ceil(8) as u32, 1, 1],
        [256, 1, 1],
        0,
        &IdxScoreP { iq: iq.ptr, kg: kgd.ptr, prm: prm.ptr, sc: sc.ptr, isq: (128f32).sqrt(), tab: 0 },
    );
    let iqv = get16(&iq, 512);
    let sref: Vec<f32> = (0..ng)
        .map(|gg| {
            (0..4).map(|hh| (0..128).map(|d| iqv[hh * 128 + d] * kgs[gg * 128 + d]).sum::<f32>().max(0.0)).sum::<f32>()
                / (128f32).sqrt()
        })
        .collect();
    let sgot = getf(&sc, ng);
    check("idx_score", &sgot, &sref, 1e-4);
    let toks = DevBuf::zeroed((512 * 4 + 4) * 4).unwrap();
    run(&c, "idx_topk", [1, 1, 1], [1024, 1, 1], 0, &IdxTopkP { sc: sc.ptr, prm: prm.ptr, toks: toks.ptr });
    let mut ord: Vec<usize> = (0..ng).collect();
    ord.sort_by(|&a, &b| sgot[b].total_cmp(&sgot[a]).then(a.cmp(&b)));
    let tk: Vec<i32> = toks.to_vec().unwrap();
    for i in 0..512 {
        for rr in 0..4 {
            assert_eq!(tk[i * 4 + rr] as usize, ord[i] * 4 + rr, "idx_topk rank {i}");
        }
    }
    for i in 0..3 {
        assert_eq!(tk[2048 + i] as usize, ng * 4 + i, "idx_topk tail");
    }
    eprintln!("idx_topk: top 512 groups and tail match");
}

// ------------------------------------------------------------------------------------------------- indexer key ring
/// The raw indexer keys live in a ring of `kv::IK_RING` rows (row = position mod IK_RING): the decode writer
/// (attn_prep) and the prefill writer (pf_attn_prep, a chunk across the wrap) put each key at its ring row and nowhere
/// else (guard rows after the ring stay untouched), and the group key readers (idx_group_key, pf_group_key) pool the
/// right 4 keys after the wrap: the same group keys as a capacity-sized buffer (the reference, from every position).
#[test]
fn indexer_key_ring() {
    use micrinf_engine_cuda::kv::IK_RING;
    let Some(c) = cuda() else { return };
    let mut r = Rng(77);
    let theta = 1e7f32;
    let guard = 64usize; // rows after the ring that no kernel may touch
    let ring = DevBuf::from_slice(&vec![0x7bffu16; (IK_RING + guard) * 128]).unwrap();
    let cap = 4 * IK_RING; // K / V rows (not checked here)
    let kc = DevBuf::zeroed(2 * cap * 272).unwrap();
    let vc = DevBuf::zeroed(2 * cap * 272).unwrap();
    let qn = dev16(&hv(&r.vec(256, 0.3)));
    let kn = dev16(&hv(&r.vec(256, 0.3)));
    let kw = hv(&r.vec(128, 0.3));
    let kwd = dev16(&kw);
    let kg = DevBuf::zeroed(cap / 4 * 256).unwrap();
    let prm = DevBuf::zeroed(32).unwrap();
    // every position's raw indexer key (the reference keeps all of them)
    let mut keys: Vec<Vec<f32>> = Vec::new();
    let group_ref = |keys: &[Vec<f32>], g: usize| -> Vec<f32> {
        let mean: Vec<f32> = (0..128).map(|d| (0..4).map(|rr| keys[g * 4 + rr][d]).sum::<f32>() / 4.0).collect();
        let mut k = rmsw(&mean, &kw);
        rope(&mut k, 4 * g, theta);
        k
    };
    let check_group = |what: &str, keys: &[Vec<f32>], g: usize| {
        let got = get16(&kg, cap / 4 * 128);
        check(&format!("{what} group {g}"), &got[g * 128..(g + 1) * 128], &group_ref(keys, g), 5e-3);
    };
    let ring_row = |pos: usize| -> Vec<f32> {
        let v: Vec<u16> = ring.to_vec().unwrap();
        let row = pos % IK_RING;
        v[row * 128..(row + 1) * 128].iter().map(|&x| f16_to_f32(x)).collect()
    };
    // 1. prefill chunks, every completed group pooled from the ring: 0..4096, 4096..8192, 8192..8200 (a chunk that
    //    starts at the wrap), then chunks that start mid-group and one across the wrap (16390..16396)
    let s_max = 4096usize;
    let qg = DevBuf::zeroed(s_max * 8192 * 2).unwrap();
    let kvd = DevBuf::zeroed(s_max * 1024 * 2).unwrap();
    let qkd = DevBuf::zeroed(s_max * 640 * 2).unwrap();
    let qp = DevBuf::zeroed(s_max * 4096 * 2).unwrap();
    let mut p0 = 0usize;
    for s in [4096usize, 4096, 8, 4094, 4096, 6, 4096, 2050] {
        let qk = hv(&r.vec(s * 640, 1.0));
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        for i in 0..s {
            keys.push(qk[i * 640 + 512..i * 640 + 640].to_vec());
        }
        let a = AttnPrepP {
            qg: qg.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: 0,
            q: qp.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ring.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(&c, "pf_attn_prep_q8", [18, s as u32, 1], [64, 1, 1], 0, &PfAttnPrepP { a, p0: p0 as i32, pt: 0 });
        let (g0, g1) = ((p0 + 3) / 4, (p0 + s) / 4);
        if g1 > g0 {
            let a = IdxGroupP { ik: ring.ptr, w: kwd.ptr, prm: 0, kg: kg.ptr, theta, eps: 1e-6, tab: 0 };
            run(&c, "pf_group_key", [(g1 - g0) as u32, 1, 1], [32, 1, 1], 0, &PfGroupP { a, g0: g0 as i32, pt: 0 });
            let got = get16(&kg, cap / 4 * 128);
            for g in g0..g1 {
                let e = err(&got[g * 128..(g + 1) * 128], &group_ref(&keys, g));
                assert!(e < 5e-3, "pf_group_key group {g} (chunk at {p0}): error {e}");
            }
        }
        p0 += s;
        // the chunk's last key is at its ring row
        check(&format!("pf_attn_prep ring row of {}", p0 - 1), &ring_row(p0 - 1), &keys[p0 - 1], 1e-3);
    }
    assert!(p0 > IK_RING + 4096, "the prefill wrapped the ring ({p0} positions)");
    // 2. decode steps on: attn_prep writes pos & (IK_RING - 1), idx_group_key pools a group whose 4 rows were all
    //    written after the wrap
    let qg1 = hv(&r.vec(8192, 1.0));
    let kv1 = hv(&r.vec(1024, 1.0));
    qg.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qg1))).unwrap();
    kvd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&kv1))).unwrap();
    for _ in 0..10 {
        let pos = keys.len();
        let qk = hv(&r.vec(640, 1.0));
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        keys.push(qk[512..640].to_vec());
        let g = if (pos + 1) % 4 == 0 { (pos / 4) as i32 } else { -1 };
        prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, 0, g, 0, 0, 0, 0, 0])).unwrap();
        let a = AttnPrepP {
            qg: qg.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: prm.ptr,
            q: qp.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ring.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(&c, "attn_prep_q8", [18, 1, 1], [64, 1, 1], 0, &a);
        let p = IdxGroupP { ik: ring.ptr, w: kwd.ptr, prm: prm.ptr, kg: kg.ptr, theta, eps: 1e-6, tab: 0 };
        run(&c, "idx_group_key", [1, 1, 1], [32, 1, 1], 0, &p);
        check("attn_prep ring row", &ring_row(pos), &keys[pos], 1e-3);
        if g >= 0 {
            check_group("idx_group_key", &keys, g as usize);
        }
    }
    // nothing past the ring was written
    let v: Vec<u16> = ring.to_vec().unwrap();
    assert!(v[IK_RING * 128..].iter().all(|&x| x == 0x7bff), "a kernel wrote past the indexer key ring");
    eprintln!(
        "indexer key ring: {} positions ({} wraps), writers and group keys match",
        keys.len(),
        keys.len() / IK_RING
    );
}

/// fmt2 test vectors (MICRINF_TEST_FMT2_DIR: raw files from the format's reference implementation): the segment states
/// of every rate (this file's reference decode), the 3INST codebook (every state, on the CPU and in a kernel), and exact
/// weights from the decode kernels for the test records read as mul1 (64..127) and 3INST ids (192..255): one-hot rotated inputs at the wrapping and middle columns of
/// the first and last segments give each row's CB_RAW[state] x scale x sqrt(cols) (gate_up, f32) and its fp16 (down).
#[test]
fn fmt2_test_vectors() {
    let Ok(dir) = std::env::var("MICRINF_TEST_FMT2_DIR") else {
        eprintln!("MICRINF_TEST_FMT2_DIR not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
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
        assert_eq!(bytes.len(), micrinf_engine_cuda::store::record_bytes(f).unwrap(), "record {f} size");
        let dot = if tag.is_empty() { String::new() } else { format!(".{tag}") };
        let (gu_rows, dn_rows) = (f32s(rd(&format!("rec_{f}{dot}.gu.f32"))), f32s(rd(&format!("rec_{f}{dot}.dn.f32"))));
        let t = table(&[&bytes[..]], &[f]);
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
/// reproduce the reference rows (fmt2-mul1-testvectors.npz, exported raw to MICRINF_TEST_MUL1_DIR) exactly, as the fmt2_test_vectors check does for the other formats.
#[test]
fn fmt2_mul1_c_gpu_decode() {
    let Ok(dir) = std::env::var("MICRINF_TEST_MUL1_DIR") else {
        eprintln!("MICRINF_TEST_MUL1_DIR not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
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
