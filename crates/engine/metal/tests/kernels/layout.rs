//! The layout model's kernels (kernels/layout.metal and its products) against CPU references in f64.
use crate::a;
use crate::common::{self, Rng};
use micrinf_engine_metal::device::gpu::{Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::prefill::{build, PfInstance, DENSE_MATMUL_PREFILL_NAX};
use micrinf_engine_metal::specs::layout::*;
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

fn one(gpu: &Gpu, inst: PfInstance) -> Pipeline {
    build(gpu, &[inst]).unwrap().pop().unwrap()
}
fn halves(g: &Gpu, v: &[f32]) -> Buffer {
    g.buffer_from(&v.iter().map(|&x| f32_to_f16(x)).collect::<Vec<u16>>()).unwrap()
}
fn ints(g: &Gpu, v: &[i32]) -> Buffer {
    g.buffer_from(v).unwrap()
}
fn rd(b: &Buffer) -> Vec<f32> {
    b.to_vec::<u16>().into_iter().map(f16_to_f32).collect()
}
/// `n` random fp16 values (as floats) in [-amp, amp).
fn rand(r: &mut Rng, n: usize, amp: f32) -> Vec<f32> {
    r.h(n, amp).into_iter().map(f16_to_f32).collect()
}
fn close(got: &[f32], want: &[f64], tol_abs: f64, tol_rel: f64, what: &str) {
    let mut worst = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}: non-finite at {i}");
        worst = worst.max((g as f64 - w).abs() / (tol_abs + tol_rel * w.abs()));
    }
    println!("{what}: worst error / tolerance = {worst:.3}");
    assert!(worst <= 1.0, "{what}: {worst:.3} x the tolerance");
}
const T: [usize; 3] = [64, 1, 1];

#[test]
fn product_with_k_a_multiple_of_64() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(5);
    for (k, n, m) in [(192usize, 128usize, 100usize), (576, 256, 70), (64, 128, 64)] {
        let rows = m.next_multiple_of(64);
        let (x, w) = (rand(&mut r, rows * k, 1.0), rand(&mut r, n * k, 0.5));
        let (xb, wb) = (halves(&gpu, &x), halves(&gpu, &w));
        let y = gpu.buffer(rows * n * 2).unwrap();
        let p = one(&gpu, DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]));
        gpu.run(|e| e.dispatch(&p, &[a(&xb), a(&wb), a(&y)], [n, rows / 64, 1], [128, 1, 1])).unwrap();
        let want: Vec<f64> =
            (0..m * n).map(|i| (0..k).map(|c| x[(i / n) * k + c] as f64 * w[(i % n) * k + c] as f64).sum()).collect();
        close(&rd(&y)[..m * n], &want, 2e-3, 2e-3, &format!("product K {k} N {n}"));
    }
}

#[test]
fn im2col_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(6);
    // (H, W, C, ld, off, k, stride, pad, dilation, V)
    for (h, w, c, ld, off, k, stride, pad, dil, v) in [
        (9usize, 7usize, 16usize, 24usize, 8usize, 3usize, 2usize, 1usize, 1usize, 8usize),
        (8, 8, 3, 4, 0, 3, 2, 1, 1, 1),
        (10, 6, 16, 16, 0, 3, 1, 2, 2, 8),
        (6, 6, 8, 8, 0, 2, 1, 0, 1, 8),
    ] {
        let (ho, wo) = ((h + 2 * pad - dil * (k - 1) - 1) / stride + 1, (w + 2 * pad - dil * (k - 1) - 1) / stride + 1);
        // 2 x 2 convolutions of the stem keep the size (the extra tap row and column are zero)
        let (ho, wo) = if k == 2 { (h, w) } else { (ho, wo) };
        let kpad = (k * k * c).next_multiple_of(64);
        let src = rand(&mut r, h * w * ld, 1.0);
        let sb = halves(&gpu, &src);
        let col = halves(&gpu, &vec![7.0; ho * wo * kpad]);
        let p = one(&gpu, LAYOUT_CONV_IM2COL.instance(&[v as i64]));
        let prm = ints(
            &gpu,
            &[
                h as i32,
                w as i32,
                c as i32,
                ld as i32,
                off as i32,
                k as i32,
                stride as i32,
                pad as i32,
                dil as i32,
                wo as i32,
                kpad as i32,
                (ho * wo) as i32,
            ],
        );
        gpu.run(|e| e.dispatch(&p, &[a(&sb), a(&prm), a(&col)], [kpad / v, ho * wo, 1], T)).unwrap();
        let got = rd(&col);
        for row in 0..ho * wo {
            let (oy, ox) = (row / wo, row % wo);
            for kk in 0..kpad {
                let mut want = 0.0;
                if kk < k * k * c {
                    let (cc, t) = (kk % c, kk / c);
                    let (y, x) = (
                        (oy * stride + (t / k) * dil) as i64 - pad as i64,
                        (ox * stride + (t % k) * dil) as i64 - pad as i64,
                    );
                    if y >= 0 && y < h as i64 && x >= 0 && x < w as i64 {
                        want = src[(y as usize * w + x as usize) * ld + off + cc];
                    }
                }
                assert_eq!(got[row * kpad + kk], want, "k {k} row {row} kk {kk}");
            }
        }
    }
}

#[test]
fn bias_activation_residual() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(7);
    let (rows, n, ldy, ldd, offd) = (37usize, 40usize, 64usize, 56usize, 8usize);
    let y = rand(&mut r, rows * ldy, 3.0);
    let bias = rand(&mut r, n, 1.0);
    let res = rand(&mut r, rows * ldd, 2.0);
    let erf = |x: f64| {
        // series, accurate to 1e-12 for |x| < 6
        let (mut sum, mut term) = (x, x);
        for i in 1..120 {
            term *= -x * x / i as f64;
            sum += term / (2 * i + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    };
    for act in 0..4i64 {
        for res_on in [0i64, 1] {
            let p = one(&gpu, LAYOUT_CONV_BIAS_ACT.instance(&[act, res_on]));
            let dst = halves(&gpu, &vec![0.0; rows * ldd]);
            let prm = ints(&gpu, &[rows as i32, n as i32, ldy as i32, ldd as i32, offd as i32, ldd as i32, 0]);
            let (yb, bb, rb) = (halves(&gpu, &y), halves(&gpu, &bias), halves(&gpu, &res));
            gpu.run(|e| e.dispatch(&p, &[a(&yb), a(&bb), a(&rb), a(&prm), a(&dst)], [n, rows, 1], T)).unwrap();
            let got = rd(&dst);
            let mut want = vec![0.0f64; rows * n];
            for i in 0..rows * n {
                let (rr, c) = (i / n, i % n);
                let v = y[rr * ldy + c] as f64 + bias[c] as f64;
                let v = match act {
                    1 => v.max(0.0),
                    2 => v / (1.0 + (-v).exp()),
                    3 => 0.5 * v * (1.0 + erf(v / 2f64.sqrt())),
                    _ => v,
                };
                want[i] = v + if res_on == 1 { res[rr * ldd + c] as f64 } else { 0.0 };
            }
            let g: Vec<f32> = (0..rows * n).map(|i| got[(i / n) * ldd + offd + i % n]).collect();
            close(&g, &want, 2e-3, 2e-3, &format!("bias act {act} res {res_on}"));
        }
    }
}

#[test]
fn depthwise_pool_copy() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(8);
    let (h, w, c, ld, off) = (11usize, 9usize, 24usize, 32usize, 8usize);
    let src = rand(&mut r, h * w * ld, 1.0);
    let sb = halves(&gpu, &src);
    for (k, stride) in [(5usize, 1usize), (3, 2)] {
        let pad = (k - 1) / 2;
        let (ho, wo) = ((h + 2 * pad - k) / stride + 1, (w + 2 * pad - k) / stride + 1);
        let (wt, bias) = (rand(&mut r, c * k * k, 0.5), rand(&mut r, c, 0.5));
        let p = one(&gpu, LAYOUT_CONV_DEPTHWISE.instance(&[1]));
        let dst = halves(&gpu, &vec![0.0; ho * wo * c]);
        let prm = ints(
            &gpu,
            &[
                h as i32,
                w as i32,
                c as i32,
                ld as i32,
                off as i32,
                ho as i32,
                wo as i32,
                c as i32,
                0,
                k as i32,
                stride as i32,
                pad as i32,
            ],
        );
        let (wb, bb) = (halves(&gpu, &wt), halves(&gpu, &bias));
        gpu.run(|e| e.dispatch(&p, &[a(&sb), a(&wb), a(&bb), a(&prm), a(&dst)], [c, ho * wo, 1], T)).unwrap();
        let mut want = vec![0.0f64; ho * wo * c];
        for (i, wv) in want.iter_mut().enumerate() {
            let (px, ch) = (i / c, i % c);
            let mut acc = bias[ch] as f64;
            for ky in 0..k {
                for kx in 0..k {
                    let (y, x) =
                        ((px / wo * stride + ky) as i64 - pad as i64, (px % wo * stride + kx) as i64 - pad as i64);
                    if y >= 0 && y < h as i64 && x >= 0 && x < w as i64 {
                        acc += src[(y as usize * w + x as usize) * ld + off + ch] as f64
                            * wt[ch * k * k + ky * k + kx] as f64;
                    }
                }
            }
            *wv = acc.max(0.0);
        }
        close(&rd(&dst), &want, 2e-3, 2e-3, &format!("depthwise {k}x{k} stride {stride}"));
    }
    // 2 x 2 max pool with zero padding right and below
    let p = one(&gpu, LAYOUT_POOL_MAX.instance(&[]));
    let dst = halves(&gpu, &vec![0.0; h * w * 40]);
    let prm = ints(&gpu, &[h as i32, w as i32, 16, ld as i32, 40, 8]);
    gpu.run(|e| e.dispatch(&p, &[a(&sb), a(&prm), a(&dst)], [16, h * w, 1], [32, 1, 1])).unwrap();
    let got = rd(&dst);
    for y in 0..h {
        for x in 0..w {
            for ch in 0..16 {
                let at = |yy: usize, xx: usize| if yy < h && xx < w { src[(yy * w + xx) * ld + ch] } else { 0.0 };
                let want = at(y, x).max(at(y, x + 1)).max(at(y + 1, x)).max(at(y + 1, x + 1));
                assert_eq!(got[(y * w + x) * 40 + 8 + ch], want, "pool {y} {x} {ch}");
            }
        }
    }
    // nearest upsampling to 2 h x 2 w
    let p = one(&gpu, LAYOUT_COPY_UPSAMPLE.instance(&[2]));
    let dst = halves(&gpu, &vec![0.0; 4 * h * w * 40]);
    let prm = ints(&gpu, &[2 * h as i32, 2 * w as i32, 16, ld as i32, off as i32, 40, 8]);
    gpu.run(|e| e.dispatch(&p, &[a(&sb), a(&prm), a(&dst)], [16, 4 * h * w, 1], [64, 1, 1])).unwrap();
    let got = rd(&dst);
    for y in 0..2 * h {
        for x in 0..2 * w {
            for ch in 0..16 {
                assert_eq!(got[(y * 2 * w + x) * 40 + 8 + ch], src[((y / 2) * w + x / 2) * ld + off + ch]);
            }
        }
    }
}

#[test]
fn add_and_layernorm() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(9);
    let (n, rows) = (13usize, 20usize);
    let (x, y) = (rand(&mut r, rows * 256, 2.0), rand(&mut r, rows * 256, 2.0));
    let (xb, yb) = (halves(&gpu, &x), halves(&gpu, &y));
    let out = halves(&gpu, &vec![9.0; rows * 256]);
    let p = one(&gpu, LAYOUT_ADD_ROWS.instance(&[]));
    let prm = ints(&gpu, &[n as i32, 256, 256, 256, 256, rows as i32]);
    gpu.run(|e| e.dispatch(&p, &[a(&xb), a(&yb), a(&prm), a(&out)], [256, rows, 1], T)).unwrap();
    let got = rd(&out);
    for i in 0..rows * 256 {
        let want = if i / 256 < n { f16_to_f32(f32_to_f16(x[i] + y[i])) } else { 0.0 };
        assert!((got[i] - want).abs() <= 1e-3 * want.abs().max(1.0), "add {i}");
    }
    let (bias, g, b) = (rand(&mut r, 256, 1.0), rand(&mut r, 256, 2.0), rand(&mut r, 256, 1.0));
    let mask: Vec<f32> = (0..rows).map(|i| (i % 3 != 0) as u8 as f32).collect();
    let (bb, gb, bbb) = (halves(&gpu, &bias), halves(&gpu, &g), halves(&gpu, &b));
    let mb = gpu.buffer_from(&mask).unwrap();
    for (res_on, mask_on) in [(1i64, 0i64), (0, 1)] {
        let p = one(&gpu, LAYOUT_LAYERNORM.instance(&[res_on, mask_on]));
        let out = halves(&gpu, &vec![9.0; rows * 256]);
        let prm = ints(&gpu, &[n as i32, 256, 256, 256]);
        gpu.run(|e| {
            e.dispatch(
                &p,
                &[a(&xb), a(&bb), a(&yb), a(&gb), a(&bbb), a(&mb), a(&prm), a(&out)],
                [32, rows, 1],
                [32, 1, 1],
            )
        })
        .unwrap();
        let got = rd(&out);
        let mut want = vec![0.0f64; rows * 256];
        for rr in 0..n {
            let m = if mask_on == 1 { mask[rr] as f64 } else { 1.0 };
            let v: Vec<f64> = (0..256)
                .map(|c| {
                    m * x[rr * 256 + c] as f64 + bias[c] as f64 + if res_on == 1 { y[rr * 256 + c] as f64 } else { 0.0 }
                })
                .collect();
            let mean = v.iter().sum::<f64>() / 256.0;
            let var = v.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / 256.0;
            for c in 0..256 {
                want[rr * 256 + c] = (v[c] - mean) / (var + 1e-5).sqrt() * g[c] as f64 + b[c] as f64;
            }
        }
        close(&got, &want, 4e-3, 4e-3, &format!("layernorm res {res_on} mask {mask_on}"));
    }
}

#[test]
fn attention_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(10);
    for n in [300usize, 625] {
        let (q, k, v) = (rand(&mut r, n * 512, 2.0), rand(&mut r, n * 512, 2.0), rand(&mut r, n * 256, 1.0));
        // q and k are the two halves of rows of 512, as the products make them
        let (qb, kb, vb) = (halves(&gpu, &q), halves(&gpu, &k), halves(&gpu, &v));
        let out = halves(&gpu, &vec![0.0; n * 256]);
        let p = one(&gpu, LAYOUT_ATTENTION.instance(&[]));
        let prm = ints(&gpu, &[n as i32, 512, 512, 256, 256]);
        gpu.run(|e| e.dispatch(&p, &[a(&qb), a(&kb), a(&vb), a(&prm), a(&out)], [128, n, 8], [128, 1, 1])).unwrap();
        let mut want = vec![0.0f64; n * 256];
        for h in 0..8 {
            for i in (0..n).step_by(7) {
                let s: Vec<f64> = (0..n)
                    .map(|j| {
                        (0..32).map(|d| q[i * 512 + h * 32 + d] as f64 * k[j * 512 + h * 32 + d] as f64).sum::<f64>()
                            / 32f64.sqrt()
                    })
                    .collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|t| (t - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..32 {
                    want[i * 256 + h * 32 + d] = (0..n).map(|j| e[j] / z * v[j * 256 + h * 32 + d] as f64).sum();
                }
            }
        }
        let got = rd(&out);
        let (g, w): (Vec<f32>, Vec<f64>) =
            (0..n * 256).filter(|i| (i / 256) % 7 == 0).map(|i| (got[i], want[i])).unzip();
        close(&g, &w, 2e-3, 4e-3, &format!("attention N {n}"));
    }
}

#[test]
fn deformable_sampling_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(11);
    let levels = [(8usize, 8usize), (4, 4), (2, 2)];
    let starts = [0usize, 64, 80];
    let (rows, q, ldow) = (84usize, 5usize, 288usize);
    let value = rand(&mut r, rows * 256, 1.0);
    let ow = rand(&mut r, q * ldow, 3.0);
    let rect: Vec<f32> =
        (0..q).flat_map(|i| [0.2 + 0.15 * i as f32, 0.9 - 0.2 * i as f32, 0.1 + 0.1 * r.f(), 0.3 * r.f()]).collect();
    let (vb, ob, rb) = (halves(&gpu, &value), halves(&gpu, &ow), gpu.buffer_from(&rect).unwrap());
    let out = halves(&gpu, &vec![0.0; q * 256]);
    let p = one(&gpu, LAYOUT_DEFORM_SAMPLE.instance(&[]));
    let mut prm = vec![ldow as i32];
    for (l, &(h, w)) in levels.iter().enumerate() {
        prm.extend([h as i32, w as i32, starts[l] as i32]);
    }
    let prm = ints(&gpu, &prm);
    gpu.run(|e| e.dispatch(&p, &[a(&vb), a(&ob), a(&rb), a(&prm), a(&out)], [256, q, 1], [32, 1, 1])).unwrap();
    let mut want = vec![0.0f64; q * 256];
    for qi in 0..q {
        for h in 0..8 {
            let logits: Vec<f64> = (0..12).map(|i| ow[qi * ldow + 192 + h * 12 + i] as f64).collect();
            let m = logits.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = logits.iter().map(|t| (t - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..32 {
                let mut acc = 0.0;
                for (l, &(lh, lw)) in levels.iter().enumerate() {
                    for pt in 0..4 {
                        let o = qi * ldow + ((h * 3 + l) * 4 + pt) * 2;
                        let lx = rect[qi * 4] as f64 + ow[o] as f64 / 4.0 * rect[qi * 4 + 2] as f64 * 0.5;
                        let ly = rect[qi * 4 + 1] as f64 + ow[o + 1] as f64 / 4.0 * rect[qi * 4 + 3] as f64 * 0.5;
                        let (px, py) = (lx * lw as f64 - 0.5, ly * lh as f64 - 0.5);
                        let (x0, y0) = (px.floor(), py.floor());
                        let mut val = 0.0;
                        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                            let (x, y) = (x0 as i64 + dx, y0 as i64 + dy);
                            if x >= 0 && y >= 0 && x < lw as i64 && y < lh as i64 {
                                let wgt = (if dx == 1 { px - x0 } else { 1.0 - (px - x0) })
                                    * (if dy == 1 { py - y0 } else { 1.0 - (py - y0) });
                                val +=
                                    wgt * value[(starts[l] + y as usize * lw + x as usize) * 256 + h * 32 + d] as f64;
                            }
                        }
                        acc += e[l * 4 + pt] / z * val;
                    }
                }
                want[qi * 256 + h * 32 + d] = acc;
            }
        }
    }
    close(&rd(&out), &want, 2e-3, 2e-3, "deformable sampling");
}

#[test]
fn topk_and_gather() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(12);
    let n = 13125usize;
    // coarse values: many ties, which must come out lower index first
    let score: Vec<f32> = (0..n).map(|_| (r.below(4000) as f32) / 16.0 - 100.0).collect();
    let sb = gpu.buffer_from(&score).unwrap();
    let idx = gpu.buffer(300 * 4).unwrap();
    let p = one(&gpu, LAYOUT_TOPK.instance(&[]));
    let prm = ints(&gpu, &[n as i32, 300]);
    gpu.run(|e| e.dispatch(&p, &[a(&sb), a(&prm), a(&idx)], [1024, 1, 1], [1024, 1, 1])).unwrap();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    let got: Vec<i32> = idx.to_vec();
    assert_eq!(got, order[..300].iter().map(|&i| i as i32).collect::<Vec<_>>());
    // gather
    let mem = rand(&mut r, n * 256, 1.0);
    let coord: Vec<f32> = (0..n * 10).map(|_| r.sym() * 5.0).collect();
    let (mb, cb) = (halves(&gpu, &mem), gpu.buffer_from(&coord).unwrap());
    let (target, quad) = (halves(&gpu, &vec![1.0; 320 * 256]), gpu.buffer(300 * 10 * 4).unwrap());
    let p = one(&gpu, LAYOUT_QUERY_GATHER.instance(&[]));
    let prm = ints(&gpu, &[300]);
    gpu.run(|e| e.dispatch(&p, &[a(&mb), a(&idx), a(&cb), a(&prm), a(&target), a(&quad)], [256, 320, 1], T)).unwrap();
    let (t, qd): (Vec<f32>, Vec<f32>) = (rd(&target), quad.to_vec());
    for q in 0..320 {
        for c in 0..256 {
            let want = if q < 300 { mem[got[q] as usize * 256 + c] } else { 0.0 };
            assert_eq!(t[q * 256 + c], want);
        }
        if q < 300 {
            assert_eq!(&qd[q * 10..][..10], &coord[got[q] as usize * 10..][..10]);
        }
    }
}

#[test]
fn query_heads_and_reference_step() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(13);
    let rows = 50usize;
    let (cy, cb, by, bb) =
        (rand(&mut r, rows * 128, 3.0), rand(&mut r, 25, 1.0), rand(&mut r, rows * 128, 3.0), rand(&mut r, 10, 1.0));
    let anchor: Vec<f32> = (0..rows * 10).map(|_| r.sym() * 3.0).collect();
    let (cyb, cbb, byb, bbb, ab) =
        (halves(&gpu, &cy), halves(&gpu, &cb), halves(&gpu, &by), halves(&gpu, &bb), gpu.buffer_from(&anchor).unwrap());
    let (cls, coord, score) =
        (gpu.buffer(rows * 100).unwrap(), gpu.buffer(rows * 40).unwrap(), gpu.buffer(rows * 4).unwrap());
    let p = one(&gpu, LAYOUT_QUERY_HEADS.instance(&[]));
    let prm = ints(&gpu, &[rows as i32, 128, 128]);
    gpu.run(|e| {
        e.dispatch(
            &p,
            &[a(&cyb), a(&cbb), a(&byb), a(&bbb), a(&ab), a(&prm), a(&cls), a(&coord), a(&score)],
            [rows, 1, 1],
            T,
        )
    })
    .unwrap();
    let (c, co, s): (Vec<f32>, Vec<f32>, Vec<f32>) = (cls.to_vec(), coord.to_vec(), score.to_vec());
    for i in 0..rows {
        let want: Vec<f64> = (0..25).map(|k| cy[i * 128 + k] as f64 + cb[k] as f64).collect();
        close(&c[i * 25..][..25], &want, 1e-5, 1e-6, "class scores");
        assert_eq!(s[i], want.iter().cloned().fold(f64::MIN, f64::max) as f32);
        let wc: Vec<f64> = (0..10).map(|k| by[i * 128 + k] as f64 + bb[k] as f64 + anchor[i * 10 + k] as f64).collect();
        close(&co[i * 10..][..10], &wc, 1e-5, 1e-6, "quad logits");
    }
    // the first quads, then one refinement
    let n = 300usize;
    let init: Vec<f32> = (0..n * 10).map(|_| r.sym() * 3.0).collect();
    let (ib, quad, pos, rect, hist) = (
        gpu.buffer_from(&init).unwrap(),
        gpu.buffer(n * 40).unwrap(),
        halves(&gpu, &vec![0.0; 320 * 128]),
        gpu.buffer(n * 16).unwrap(),
        gpu.buffer(6 * n * 40).unwrap(),
    );
    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
    let rect_of = |q: &[f64]| {
        let xs: Vec<f64> = (0..4).map(|i| q[2 + 2 * i] - 0.5).collect();
        let ys: Vec<f64> = (0..4).map(|i| q[3 + 2 * i] - 0.5).collect();
        let sp = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min);
        [q[0], q[1], sp(&xs), sp(&ys)]
    };
    let first = one(&gpu, LAYOUT_REFERENCE_STEP.instance(&[1]));
    let (delta, dbias) = (halves(&gpu, &vec![0.0; 320 * 128]), halves(&gpu, &[0.0; 10]));
    let prm = ints(&gpu, &[n as i32, 128, 0]);
    gpu.run(|e| {
        e.dispatch(
            &first,
            &[a(&delta), a(&dbias), a(&ib), a(&prm), a(&quad), a(&pos), a(&rect), a(&hist)],
            [n, 1, 1],
            T,
        )
    })
    .unwrap();
    let q0: Vec<f64> = init.iter().map(|&x| sig(x as f64)).collect();
    close(&quad.to_vec::<f32>(), &q0, 1e-6, 1e-5, "first quads");
    let rc: Vec<f32> = rect.to_vec();
    for i in 0..n {
        close(&rc[i * 4..][..4], &rect_of(&q0[i * 10..][..10]), 1e-5, 1e-5, "rectangle");
    }
    let (dl, db) = (rand(&mut r, 320 * 128, 1.0), rand(&mut r, 10, 0.5));
    let (dlb, dbb) = (halves(&gpu, &dl), halves(&gpu, &db));
    let step = one(&gpu, LAYOUT_REFERENCE_STEP.instance(&[0]));
    let prm = ints(&gpu, &[n as i32, 128, 2]);
    gpu.run(|e| {
        e.dispatch(&step, &[a(&dlb), a(&dbb), a(&ib), a(&prm), a(&quad), a(&pos), a(&rect), a(&hist)], [n, 1, 1], T)
    })
    .unwrap();
    let q1: Vec<f64> = (0..n * 10)
        .map(|i| {
            let x = (q0[i] as f32 as f64).clamp(0.0, 1.0);
            sig(dl[(i / 10) * 128 + i % 10] as f64 + db[i % 10] as f64 + (x.max(1e-5) / (1.0 - x).max(1e-5)).ln())
        })
        .collect();
    close(&quad.to_vec::<f32>(), &q1, 1e-5, 1e-4, "refined quads");
    close(&hist.to_vec::<f32>()[2 * n * 10..][..n * 10], &q1, 1e-5, 1e-4, "history of layer 2");
    let p: Vec<f32> = rd(&pos);
    for i in 0..n {
        close(&p[i * 128..][..10], &q1[i * 10..][..10], 2e-3, 2e-3, "position head input");
    }
}

#[test]
fn reading_order_kernels() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(14);
    let n = 300usize;
    let qk = rand(&mut r, 320 * 128, 1.5);
    let qb = halves(&gpu, &qk);
    let dot =
        |i: usize, j: usize| (0..64).map(|d| qk[i * 128 + d] as f64 * qk[j * 128 + 64 + d] as f64).sum::<f64>() / 8.0;
    let prm = ints(&gpu, &[n as i32, 128]);
    for anti in [0i64, 1] {
        let p = one(&gpu, LAYOUT_ORDER_PAIR_SCORES.instance(&[anti]));
        let out = gpu.buffer(n * n * 4).unwrap();
        gpu.run(|e| e.dispatch(&p, &[a(&qb), a(&prm), a(&out)], [n, n, 1], [16, 16, 1])).unwrap();
        let want: Vec<f64> = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                if anti == 1 {
                    dot(i, j) - dot(j, i)
                } else {
                    dot(i, j) - if i == j { 1e4 } else { 0.0 }
                }
            })
            .collect();
        close(&out.to_vec::<f32>(), &want, 1e-3, 1e-5, &format!("pair scores anti {anti}"));
    }
    // adjacency, products, fusion
    let succ: Vec<f32> = (0..n * n).map(|k| if k / n == k % n { -1e4 } else { r.sym() * 4.0 - 2.0 }).collect();
    let (sb, adj, p1, p2, out) = (
        gpu.buffer_from(&succ).unwrap(),
        gpu.buffer(n * n * 4).unwrap(),
        gpu.buffer(n * n * 4).unwrap(),
        gpu.buffer(n * n * 4).unwrap(),
        gpu.buffer(n * n * 4).unwrap(),
    );
    let np = ints(&gpu, &[n as i32]);
    let pa = one(&gpu, LAYOUT_ORDER_ADJACENCY.instance(&[]));
    gpu.run(|e| e.dispatch(&pa, &[a(&sb), a(&np), a(&adj)], [128, n, 1], [128, 1, 1])).unwrap();
    let mut wadj = vec![0.0f64; n * n];
    for i in 0..n {
        let row: Vec<f64> =
            (0..n).map(|j| if i == j { 0.0 } else { 1.0 / (1.0 + (-(succ[i * n + j] as f64)).exp()) }).collect();
        let z = row.iter().sum::<f64>().max(1.0);
        for j in 0..n {
            wadj[i * n + j] = row[j] / z;
        }
    }
    close(&adj.to_vec::<f32>(), &wadj, 1e-6, 1e-5, "adjacency");
    let (damp, weight) = (gpu.buffer_from(&[0.5f32]).unwrap(), gpu.buffer_from(&[0.75f32]).unwrap());
    let mm = one(&gpu, LAYOUT_ORDER_PRODUCT.instance(&[]));
    gpu.run(|e| {
        e.dispatch(&mm, &[a(&adj), a(&adj), a(&damp), a(&np), a(&p1)], [n, n, 1], [16, 16, 1])?;
        e.dispatch(&mm, &[a(&adj), a(&p1), a(&damp), a(&np), a(&p2)], [n, n, 1], [16, 16, 1])
    })
    .unwrap();
    let prod = |x: &[f64], y: &[f64]| -> Vec<f64> {
        (0..n * n).map(|k| 0.5 * (0..n).map(|t| x[(k / n) * n + t] * y[t * n + k % n]).sum::<f64>()).collect()
    };
    let w1 = prod(&wadj, &wadj);
    let w2 = prod(&wadj, &w1);
    close(&p2.to_vec::<f32>(), &w2, 1e-6, 1e-4, "closure power");
    let rel: Vec<f32> = (0..n * n).map(|_| r.sym() * 3.0).collect();
    let rb = gpu.buffer_from(&rel).unwrap();
    let fuse = one(&gpu, LAYOUT_ORDER_FUSE.instance(&[]));
    gpu.run(|e| {
        e.dispatch(&fuse, &[a(&adj), a(&p1), a(&p2), a(&rb), a(&weight), a(&np), a(&out)], [n, n, 1], [16, 16, 1])
    })
    .unwrap();
    let cl: Vec<f64> = (0..n * n).map(|k| wadj[k] + w1[k] + w2[k]).collect();
    let want: Vec<f64> = (0..n * n).map(|k| 0.75 * (cl[k] - cl[(k % n) * n + k / n]) + rel[k] as f64).collect();
    close(&out.to_vec::<f32>(), &want, 1e-5, 1e-4, "fused relative order");
}
