//! The image tower's kernels (kernels/vision.metal and its products) against CPU references in f64.
use crate::a;
use crate::common::{self, Rng};
use micrinf_engine_common::vision::{vision_rope, Grid};
use micrinf_engine_metal::device::gpu::{Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::prefill::{
    build, DENSE_MATMUL_INT8_PREFILL_NAX, DENSE_MATMUL_PREFILL_NAX, VISION_ATTENTION_FLASH, VISION_ATTENTION_FLASH_NAX,
    VISION_ATTENTION_PAD80_NAX, VISION_BIAS_ADD, VISION_BIAS_GELU, VISION_EMBED_ADD, VISION_LAYERNORM, VISION_QKV_ROPE,
    VISION_RESIDUAL_ADD, VISION_ROTATE_QUANT,
};
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

fn one(gpu: &Gpu, inst: micrinf_engine_metal::qwen4::specs::prefill::PfInstance) -> Pipeline {
    build(gpu, &[inst]).unwrap().pop().unwrap()
}
fn halves(g: &Gpu, v: &[u16]) -> Buffer {
    g.buffer_from(v).unwrap()
}
fn rd(b: &Buffer) -> Vec<f32> {
    b.to_vec::<u16>().into_iter().map(f16_to_f32).collect()
}
/// fp16 values and their f32 reading.
fn rand_h(r: &mut Rng, n: usize, amp: f32) -> (Vec<u16>, Vec<f32>) {
    let h = r.h(n, amp);
    let f = h.iter().map(|&x| f16_to_f32(x)).collect();
    (h, f)
}
/// exact erf in f64 (series for small, continued fraction for large arguments)
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let v = if ax < 3.0 {
        let (mut sum, mut term) = (ax, ax);
        for n in 1..200 {
            term *= -ax * ax / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        let mut f = 0.0;
        for k in (1..60).rev() {
            f = k as f64 / 2.0 / (ax + f);
        }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * (ax + f))
    };
    v.copysign(x)
}
fn worst(got: &[f32], want: &[f64], tol_abs: f64, tol_rel: f64, what: &str) {
    let mut w = 0.0f64;
    for (i, (&g, &r)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}: non-finite at {i}");
        let e = (g as f64 - r).abs() / (tol_abs + tol_rel * r.abs());
        w = w.max(e);
    }
    println!("{what}: worst error / tolerance = {w:.3}");
    assert!(w <= 1.0, "{what}: error {w:.3} x the tolerance");
}

#[test]
fn layernorm_matches() {
    let Some(gpu) = common::gpu() else { return };
    let p = one(&gpu, VISION_LAYERNORM.instance(&[6]));
    let mut r = Rng(1);
    let (n, rows) = (13usize, 20usize);
    let h: Vec<f32> = (0..rows * 1152).map(|_| r.sym() * 6.0 + 2.0).collect();
    let (gh, gf) = rand_h(&mut r, 1152, 2.0);
    let (bh, bf) = rand_h(&mut r, 1152, 1.0);
    let x = gpu.buffer_from(&vec![0x7e00u16; rows * 1152]).unwrap();
    let hb = gpu.buffer_from(&h).unwrap();
    let prm = gpu.buffer_from(&[n as i32]).unwrap();
    let (gb, bb) = (halves(&gpu, &gh), halves(&gpu, &bh));
    gpu.run(|e| e.dispatch(&p, &[a(&hb), a(&gb), a(&bb), a(&prm), a(&x)], [128, rows, 1], [128, 1, 1])).unwrap();
    let got = rd(&x);
    let mut want = vec![0.0f64; rows * 1152];
    for t in 0..n {
        let row: Vec<f64> = h[t * 1152..][..1152].iter().map(|&v| v as f64).collect();
        let m = row.iter().sum::<f64>() / 1152.0;
        let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / 1152.0;
        for c in 0..1152 {
            want[t * 1152 + c] = (row[c] - m) / (var + 1e-6).sqrt() * gf[c] as f64 + bf[c] as f64;
        }
    }
    worst(&got, &want, 2e-3, 2e-3, "layernorm");
    assert!(got[n * 1152..].iter().all(|&v| v == 0.0), "rows >= n are zero");
}

#[test]
fn embed_add_matches() {
    let Some(gpu) = common::gpu() else { return };
    let p = one(&gpu, VISION_EMBED_ADD.instance(&[]));
    let mut r = Rng(2);
    let (n, rows) = (9usize, 12usize);
    let (yh, yf) = rand_h(&mut r, rows * 1152, 3.0);
    let (bh, bf) = rand_h(&mut r, 1152, 1.0);
    let (ph, pf) = rand_h(&mut r, 2304 * 1152, 1.0);
    let idx: Vec<u32> = (0..rows * 4).map(|_| r.below(2304) as u32).collect();
    let wgt: Vec<f32> = (0..rows * 4).map(|_| r.f()).collect();
    let h = gpu.buffer_from(&vec![f32::NAN; rows * 1152]).unwrap();
    let prm = gpu.buffer_from(&[n as i32]).unwrap();
    let (yb, bb, pb) = (halves(&gpu, &yh), halves(&gpu, &bh), halves(&gpu, &ph));
    let (ib, wb) = (gpu.buffer_from(&idx).unwrap(), gpu.buffer_from(&wgt).unwrap());
    gpu.run(|e| {
        e.dispatch(&p, &[a(&yb), a(&bb), a(&pb), a(&ib), a(&wb), a(&prm), a(&h)], [1152, rows, 1], [128, 1, 1])
    })
    .unwrap();
    let got = h.to_vec::<f32>();
    let mut want = vec![0.0f64; rows * 1152];
    for t in 0..n {
        for c in 0..1152 {
            let mut v = yf[t * 1152 + c] as f64 + bf[c] as f64;
            for k in 0..4 {
                v += wgt[t * 4 + k] as f64 * pf[idx[t * 4 + k] as usize * 1152 + c] as f64;
            }
            want[t * 1152 + c] = v;
        }
    }
    worst(&got, &want, 1e-4, 1e-5, "embed_add");
}

#[test]
fn qkv_rope_matches() {
    let Some(gpu) = common::gpu() else { return };
    let p = one(&gpu, VISION_QKV_ROPE.instance(&[72]));
    let mut r = Rng(3);
    let grid = Grid { h: 6, w: 8 };
    let (n, np) = (grid.patches(), 64usize);
    let (qh, qf) = rand_h(&mut r, np * 3456, 2.0);
    let (bh, bf) = rand_h(&mut r, 3456, 1.0);
    let rope = vision_rope(grid);
    let cs: Vec<f32> =
        (0..n).flat_map(|t| rope.cos[t * 36..][..36].iter().chain(&rope.sin[t * 36..][..36])).copied().collect();
    let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
    let out = |_: usize| gpu.buffer_from(&vec![0x7e00u16; 16 * np * 72]).unwrap();
    let (q, k, v) = (out(0), out(1), out(2));
    let (qb, bb, cb) = (halves(&gpu, &qh), halves(&gpu, &bh), gpu.buffer_from(&cs).unwrap());
    gpu.run(|e| e.dispatch(&p, &[a(&qb), a(&bb), a(&cb), a(&prm), a(&q), a(&k), a(&v)], [576, np, 1], [192, 1, 1]))
        .unwrap();
    let (gq, gk, gv) = (rd(&q), rd(&k), rd(&v));
    let (mut wq, mut wk, mut wv) = (vec![0.0f64; 16 * np * 72], vec![0.0f64; 16 * np * 72], vec![0.0f64; 16 * np * 72]);
    for t in 0..n {
        for hd in 0..16 {
            let at = |part: usize, d: usize| {
                qf[t * 3456 + part * 1152 + hd * 72 + d] as f64 + bf[part * 1152 + hd * 72 + d] as f64
            };
            for d in 0..72 {
                let (c, s) = (cs[t * 72 + d % 36] as f64, cs[t * 72 + 36 + d % 36] as f64);
                let rot = |part: usize| {
                    let (x, other) = (at(part, d), if d < 36 { -at(part, d + 36) } else { at(part, d - 36) });
                    x * c + other * s
                };
                wq[(hd * np + t) * 72 + d] = rot(0);
                wk[(hd * np + t) * 72 + d] = rot(1);
                wv[(hd * np + t) * 72 + d] = at(2, d);
            }
        }
    }
    worst(&gq, &wq, 5e-3, 2e-3, "qkv_rope q");
    worst(&gk, &wk, 5e-3, 2e-3, "qkv_rope k");
    worst(&gv, &wv, 5e-3, 2e-3, "qkv_rope v");
}

#[test]
fn bias_kernels_match() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(4);
    let (n, rows) = (7usize, 10usize);
    for (c, mode) in [(4352usize, 0i64), (4608, 1)] {
        let p = one(&gpu, VISION_BIAS_GELU.instance(&[c as i64, mode]));
        let (xh, xf) = rand_h(&mut r, rows * c, 6.0);
        let (bh, bf) = rand_h(&mut r, c, 1.0);
        let (x, bb) = (halves(&gpu, &xh), halves(&gpu, &bh));
        let prm = gpu.buffer_from(&[n as i32]).unwrap();
        gpu.run(|e| e.dispatch(&p, &[a(&bb), a(&prm), a(&x)], [c, rows, 1], [128, 1, 1])).unwrap();
        let got = rd(&x);
        let want: Vec<f64> = (0..rows * c)
            .map(|i| {
                let v = xf[i] as f64 + if i / c < n { bf[i % c] as f64 } else { 0.0 };
                if i / c >= n {
                    return xf[i] as f64;
                }
                if mode == 0 {
                    0.5 * v * (1.0 + (0.7978845608028654 * (v + 0.044715 * v * v * v)).tanh())
                } else {
                    0.5 * v * (1.0 + erf(v / 2f64.sqrt()))
                }
            })
            .collect();
        worst(&got, &want, 2e-3, 2e-3, if mode == 0 { "gelu tanh" } else { "gelu erf" });
    }
    let p = one(&gpu, VISION_BIAS_ADD.instance(&[2048]));
    let (xh, xf) = rand_h(&mut r, rows * 2048, 3.0);
    let (bh, bf) = rand_h(&mut r, 2048, 1.0);
    let (x, bb) = (halves(&gpu, &xh), halves(&gpu, &bh));
    let prm = gpu.buffer_from(&[n as i32]).unwrap();
    gpu.run(|e| e.dispatch(&p, &[a(&bb), a(&prm), a(&x)], [2048, rows, 1], [128, 1, 1])).unwrap();
    let want: Vec<f64> =
        (0..rows * 2048).map(|i| xf[i] as f64 + if i / 2048 < n { bf[i % 2048] as f64 } else { 0.0 }).collect();
    worst(&rd(&x), &want, 3e-3, 2e-3, "bias_add");

    let p = one(&gpu, VISION_RESIDUAL_ADD.instance(&[]));
    let (yh, yf) = rand_h(&mut r, rows * 1152, 3.0);
    let (bh, bf) = rand_h(&mut r, 1152, 1.0);
    let h0: Vec<f32> = (0..rows * 1152).map(|_| r.sym() * 50.0).collect();
    let h = gpu.buffer_from(&h0).unwrap();
    let (yb, bb) = (halves(&gpu, &yh), halves(&gpu, &bh));
    let prm = gpu.buffer_from(&[n as i32]).unwrap();
    gpu.run(|e| e.dispatch(&p, &[a(&yb), a(&bb), a(&prm), a(&h)], [1152, n, 1], [128, 1, 1])).unwrap();
    let want: Vec<f64> = (0..rows * 1152)
        .map(|i| h0[i] as f64 + if i / 1152 < n { yf[i] as f64 + bf[i % 1152] as f64 } else { 0.0 })
        .collect();
    worst(&h.to_vec::<f32>(), &want, 1e-4, 1e-6, "residual_add");
}

/// Attention at `n` patches against softmax in f64 for the given heads and query rows; padded rows are finite.
fn attention_case(gpu: &Gpu, n: usize, heads: &[usize], rows: &[usize], kind: u8) {
    let nax = kind > 0;
    let p = one(
        gpu,
        match kind {
            0 => VISION_ATTENTION_FLASH.instance(&[]),
            1 => VISION_ATTENTION_FLASH_NAX.instance(&[]),
            _ => VISION_ATTENTION_PAD80_NAX.instance(&[]),
        },
    );
    let mut r = Rng(5 + n as u64);
    let np = n.next_multiple_of(64);
    // (the matrix-unit forms read rows of 96 (flash_nax) or 80 (pad80_nax) values, the rest zero; the buffer has 64 rows
    // more than the heads)
    let ld = match kind {
        0 => 72,
        1 => 96,
        _ => 80,
    };
    let mk = |r: &mut Rng, amp: f32| {
        let mut v = vec![0u16; (16 * np + 64) * ld];
        for hd in 0..16 {
            for t in 0..n {
                for d in 0..72 {
                    v[(hd * np + t) * ld + d] = f32_to_f16(r.sym() * amp);
                }
            }
        }
        v
    };
    let (qh, kh, vh) = (mk(&mut r, 2.0), mk(&mut r, 2.0), mk(&mut r, 1.0));
    let out = gpu.buffer_from(&vec![0x7e00u16; np * 1152]).unwrap();
    let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
    let (q, k, v) = (halves(gpu, &qh), halves(gpu, &kh), halves(gpu, &vh));
    let (grid, tg) = if nax { ([np / 64 * 192, 16, 1], [192, 1, 1]) } else { ([np / 32 * 128, 16, 1], [128, 1, 1]) };
    gpu.run(|e| e.dispatch(&p, &[a(&q), a(&k), a(&v), a(&prm), a(&out)], grid, tg)).unwrap();
    let got = rd(&out);
    assert!(got.iter().all(|x| x.is_finite()), "n={n}: NaN or inf in the output (padded rows included)");
    let f = |b: &[u16], hd: usize, t: usize, d: usize| f16_to_f32(b[(hd * np + t) * ld + d]) as f64;
    let (mut gs, mut ws) = (Vec::new(), Vec::new());
    for &hd in heads {
        for &t in rows.iter().filter(|&&t| t < n) {
            let s: Vec<f64> = (0..n)
                .map(|j| (0..72).map(|d| f(&qh, hd, t, d) * f(&kh, hd, j, d)).sum::<f64>() / 72f64.sqrt())
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..72 {
                ws.push((0..n).map(|j| e[j] * f(&vh, hd, j, d)).sum::<f64>() / z);
                gs.push(got[t * 1152 + hd * 72 + d]);
            }
        }
    }
    worst(&gs, &ws, 2e-3, 5e-3, &format!("attention n={n} kind={kind}"));
}

#[test]
fn attention_matches() {
    let Some(gpu) = common::gpu() else { return };
    for nax in [0u8, 1, 2] {
        let all: Vec<usize> = (0..16).collect();
        attention_case(&gpu, 4, &all, &(0..4).collect::<Vec<_>>(), nax);
        attention_case(&gpu, 13, &all, &(0..13).collect::<Vec<_>>(), nax);
        attention_case(&gpu, 100, &all, &(0..100).collect::<Vec<_>>(), nax);
        attention_case(&gpu, 1000, &[0, 7, 15], &[0, 1, 31, 32, 500, 997, 999], nax);
        attention_case(&gpu, 6144, &[0, 9], &[0, 5, 31, 32, 3000, 6000, 6143], nax);
    }
}

#[test]
fn products_match() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(6);
    let m = 70usize;
    for (k, n) in
        [(768usize, 1152usize), (1152, 3456), (1152, 1152), (1152, 4352), (4352, 1152), (4608, 4608), (4608, 2048)]
    {
        let p = one(&gpu, DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]));
        let mp = m.next_multiple_of(64);
        let (xh, xf) = rand_h(&mut r, mp * k, 1.0);
        let (wh, wf) = rand_h(&mut r, n * k, 0.1);
        let y = gpu.buffer_from(&vec![0x7e00u16; mp * n]).unwrap();
        let (x, w) = (halves(&gpu, &xh), halves(&gpu, &wh));
        gpu.run(|e| e.dispatch(&p, &[a(&x), a(&w), a(&y)], [n, mp / 64, 1], [128, 1, 1])).unwrap();
        let got = rd(&y);
        let (mut gs, mut ws) = (Vec::new(), Vec::new());
        for t in [0, 1, 33, 63, 64, 69] {
            for c in (0..n).step_by(97).chain([n - 1]) {
                ws.push((0..k).map(|i| xf[t * k + i] as f64 * wf[c * k + i] as f64).sum::<f64>());
                gs.push(got[t * n + c]);
            }
        }
        worst(&gs, &ws, 3e-3 * (k as f64 / 1000.0).sqrt(), 2e-3, &format!("product {k}x{n}"));
    }
}

/// The whole tower on one image, written to be compared with the original model's reference implementation (outside
/// this repository).
/// `MICRINF_VISION_DIR=<vision folder>`, `MICRINF_VISION_RGB=<raw rgb file>:<height>:<width>`,
/// `MICRINF_VISION_OUT=<folder>` (gets `patches.f32`, `rows.f16`, `grid.txt`); skipped without them.
#[test]
fn tower_rows_for_the_reference() {
    use micrinf_engine_common::vision::{prepare_image, ImageLimits};
    let (Ok(dir), Ok(rgb), Ok(out)) =
        (std::env::var("MICRINF_VISION_DIR"), std::env::var("MICRINF_VISION_RGB"), std::env::var("MICRINF_VISION_OUT"))
    else {
        eprintln!("skipped: MICRINF_VISION_DIR / MICRINF_VISION_RGB / MICRINF_VISION_OUT not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let parts: Vec<&str> = rgb.rsplitn(3, ':').collect();
    let (w, h): (usize, usize) = (parts[0].parse().unwrap(), parts[1].parse().unwrap());
    let bytes = std::fs::read(parts[2]).unwrap();
    assert_eq!(bytes.len(), h * w * 3);
    let patches = prepare_image(&bytes, h, w, ImageLimits::default(), 1).unwrap();
    let t = std::time::Instant::now();
    let tower = micrinf_engine_metal::qwen4::vision::Tower::open(&gpu, std::path::Path::new(&dir)).unwrap();
    let t_open = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let rows = tower.run(&patches).unwrap();
    let t_run = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    tower.run(&patches).unwrap();
    println!(
        "tower: open {t_open:.2} s, first pass {t_run:.3} s, second pass {:.3} s, {} rows",
        t.elapsed().as_secs_f64(),
        rows.rows
    );
    std::fs::create_dir_all(&out).unwrap();
    let o = std::path::Path::new(&out);
    let f32b: Vec<u8> = patches.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(o.join("patches.f32"), f32b).unwrap();
    let r: Vec<u16> = rows.buf.to_vec();
    let r16: Vec<u8> = r[..rows.rows * 2048].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(o.join("rows.f16"), r16).unwrap();
    std::fs::write(o.join("grid.txt"), format!("{} {}\n", patches.grid.h, patches.grid.w)).unwrap();
}

/// The tower's time by image size (random patches): every size in order and turned round
/// (`MICRINF_VISION_ATTENTION=flash`: the older attention form). `MICRINF_VISION_DIR=<vision folder>`; skipped
/// without it. Prints, asserts nothing.
#[test]
fn tower_time_by_size() {
    use micrinf_engine_common::vision::{Grid, Patches};
    let Ok(dir) = std::env::var("MICRINF_VISION_DIR") else {
        eprintln!("skipped: MICRINF_VISION_DIR not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let tower = micrinf_engine_metal::qwen4::vision::Tower::open(&gpu, std::path::Path::new(&dir)).unwrap();
    let grids = [(48, 48), (56, 50), (64, 56), (76, 52), (92, 52), (96, 64)];
    let mut state = 12345u64;
    let mut make = |h: usize, w: usize| {
        let data: Vec<f32> = (0..h * w * 768)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        Patches { grid: Grid { h, w }, temporal: 1, data }
    };
    let images: Vec<Patches> = grids.iter().map(|&(h, w)| make(h, w)).collect();
    let order: Vec<usize> = (0..grids.len()).chain((0..grids.len()).rev()).collect();
    for i in order {
        let t = std::time::Instant::now();
        tower.run(&images[i]).unwrap();
        let s = t.elapsed().as_secs_f64();
        let n = images[i].grid.patches();
        println!("tower {n:5} patches: {s:.3} s, {:.1} us per patch", s * 1e6 / n as f64);
    }
}

/// The tower is deterministic: the same image twice gives the same bits (so rows kept from the first run are what a
/// new run would make). `MICRINF_VISION_DIR=<vision folder>`; skipped without it.
#[test]
fn tower_rows_are_the_same_bits_every_time() {
    use micrinf_engine_common::vision::{Grid, Patches};
    let Ok(dir) = std::env::var("MICRINF_VISION_DIR") else {
        eprintln!("skipped: MICRINF_VISION_DIR not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let tower = micrinf_engine_metal::qwen4::vision::Tower::open(&gpu, std::path::Path::new(&dir)).unwrap();
    let (h, w) = (20, 14);
    let data: Vec<f32> = (0..h * w * 768).map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0).collect();
    let p = Patches { grid: Grid { h, w }, temporal: 1, data };
    let (a, b) = (tower.run(&p).unwrap(), tower.run(&p).unwrap());
    assert_eq!(a.rows, b.rows);
    let (x, y): (Vec<u16>, Vec<u16>) = (a.buf.to_vec(), b.buf.to_vec());
    assert!(x[..a.rows * 2048] == y[..a.rows * 2048], "two runs differ");
}

/// Time of the matrix-unit attention forms at the OCR tower's patch counts: vision_attention_flash_nax (heads of 96) and
/// vision_attention_pad80_nax (80), alternating, best of 7 per round, 3 rounds (printed; rough while the GPU is shared).
#[test]
fn attention_time() {
    let Some(gpu) = common::gpu() else { return };
    for n in [1288usize, 5040] {
        let np = n.next_multiple_of(64);
        let mut r = Rng(9);
        let bufs = |ld: usize, r: &mut Rng| {
            let mk = |r: &mut Rng| {
                let mut v = vec![0u16; (16 * np + 64) * ld];
                for hd in 0..16 {
                    for t in 0..n {
                        for d in 0..72 {
                            v[(hd * np + t) * ld + d] = f32_to_f16(r.sym());
                        }
                    }
                }
                halves(&gpu, &v)
            };
            (mk(r), mk(r), mk(r))
        };
        let b96 = bufs(96, &mut r);
        let b80 = bufs(80, &mut r);
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        let out = gpu.buffer(np * 1152 * 2).unwrap();
        let p96 = one(&gpu, VISION_ATTENTION_FLASH_NAX.instance(&[]));
        let p80 = one(&gpu, VISION_ATTENTION_PAD80_NAX.instance(&[]));
        for round in 0..3 {
            for (name, p, b) in [("flash_nax (96)", &p96, &b96), ("pad80_nax (80)", &p80, &b80)] {
                let mut best = f64::MAX;
                for _ in 0..7 {
                    let t = gpu
                        .run(|e| {
                            e.dispatch(
                                p,
                                &[a(&b.0), a(&b.1), a(&b.2), a(&prm), a(&out)],
                                [np / 64 * 192, 16, 1],
                                [192, 1, 1],
                            )
                        })
                        .unwrap();
                    best = best.min(t.seconds * 1e3);
                }
                println!("attention {name} n {n:5} round {round}: best {best:7.2} ms (one layer)");
            }
        }
    }
}

/// The rotation the kernel and the weights use: signs by a hash of the column, Hadamard in blocks of 128, / sqrt 128.
fn rotated(row: &[f32]) -> Vec<f64> {
    let mut v: Vec<f64> = row
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let mut h = (i as u32).wrapping_mul(0x9E37_79B1);
            h ^= h >> 15;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
            if (h >> 7) & 1 == 1 {
                -(x as f64)
            } else {
                x as f64
            }
        })
        .collect();
    for blk in v.chunks_mut(128) {
        let src = blk.to_vec();
        for (j, d) in blk.iter_mut().enumerate() {
            // H[j][i] = (-1)^popcount(i & j)
            *d = (0..128).map(|i| if (i & j).count_ones() % 2 == 1 { -src[i] } else { src[i] }).sum::<f64>()
                / 128f64.sqrt();
        }
    }
    v
}

#[test]
fn rotate_quant_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(11);
    for k in [1152usize, 4352, 4608] {
        let p = one(&gpu, VISION_ROTATE_QUANT.instance(&[k as i64]));
        let rows = 6usize;
        let (mut xh, mut xf) = rand_h(&mut r, rows * k, 2.0);
        // an outlier channel in row 1 and an all-zero row 2
        xh[k + 5] = f32_to_f16(300.0);
        xf[k + 5] = f16_to_f32(xh[k + 5]);
        for i in 0..k {
            xh[2 * k + i] = 0;
            xf[2 * k + i] = 0.0;
        }
        let x = halves(&gpu, &xh);
        let xq = gpu.buffer(rows * k).unwrap();
        let xs = gpu.buffer(rows * 4).unwrap();
        gpu.run(|e| e.dispatch(&p, &[a(&x), a(&xq), a(&xs)], [128, rows, 1], [128, 1, 1])).unwrap();
        let (q, s) = (xq.to_vec::<i8>(), xs.to_vec::<f32>());
        for row in 0..rows {
            let want = rotated(&xf[row * k..][..k]);
            let m = want.iter().fold(0f64, |m, x| m.max(x.abs()));
            assert!(
                (s[row] as f64 - m / 127.0).abs() <= 1e-5 * (m / 127.0) + 1e-12,
                "k {k} row {row}: scale {} vs {}",
                s[row],
                m / 127.0
            );
            let worst = (0..k).map(|i| (q[row * k + i] as f64 * s[row] as f64 - want[i]).abs()).fold(0f64, f64::max);
            // half a step, a little for the f32 transform
            assert!(worst <= 0.5 * s[row] as f64 + 1e-4 * m + 1e-9, "k {k} row {row}: worst {worst} step {}", s[row]);
        }
        println!("rotate_quant K {k}: ok");
    }
}

#[test]
fn int8_product_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(12);
    let m = 70usize;
    for (k, n) in [(1152usize, 3456usize), (1152, 1152), (1152, 4352), (4352, 1152), (4608, 4608), (4608, 1024)] {
        let p = one(&gpu, DENSE_MATMUL_INT8_PREFILL_NAX.instance(&[k as i64, n as i64]));
        let mp = m.next_multiple_of(64);
        let xq: Vec<i8> = (0..mp * k).map(|_| (r.sym() * 127.0) as i8).collect();
        let wq: Vec<i8> = (0..n * k).map(|_| (r.sym() * 127.0) as i8).collect();
        let xs: Vec<f32> = (0..mp).map(|i| 0.001 + 0.0001 * i as f32).collect();
        let ws: Vec<f32> = (0..n).map(|i| 0.0005 + 0.00001 * (i % 97) as f32).collect();
        let (xb, wb) = (gpu.buffer_from(&xq).unwrap(), gpu.buffer_from(&wq).unwrap());
        let (xsb, wsb) = (gpu.buffer_from(&xs).unwrap(), gpu.buffer_from(&ws).unwrap());
        let y = gpu.buffer(mp * n * 2).unwrap();
        gpu.run(|e| e.dispatch(&p, &[a(&xb), a(&wb), a(&xsb), a(&wsb), a(&y)], [n, mp / 64, 1], [128, 1, 1])).unwrap();
        let got = rd(&y);
        let (mut gs, mut ws_) = (Vec::new(), Vec::new());
        for t in [0usize, 1, 33, 63, 64, 69] {
            for c in (0..n).step_by(89).chain([n - 1]) {
                let acc: i64 = (0..k).map(|i| xq[t * k + i] as i64 * wq[c * k + i] as i64).sum();
                ws_.push(acc as f64 * xs[t] as f64 * ws[c] as f64);
                gs.push(got[t * n + c]);
            }
        }
        // exact sums: the fp16 rounding of the result is all
        worst(&gs, &ws_, 1e-3, 1e-3, &format!("int8 product {k}x{n}"));
    }
}
