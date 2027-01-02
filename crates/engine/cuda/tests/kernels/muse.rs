//! Muse Glimmer's kernels (kernels/muse/) on random data: every weight format decodes to the CPU reference's codes
//! (the FM formats through the load-time permutation), the products equal a CPU reference bit for bit and give every row
//! the same bits at every row count (so decode steps, verify passes and prefill chunks agree), and the rotations of the
//! warp kernel equal those of the split kernels.
use micrinf_engine_cuda::cuda::DevBuf;
use micrinf_engine_cuda::muse::codes::{self, Format};
use micrinf_engine_cuda::muse::gpu::Gpu;
use micrinf_engine_cuda::muse::linear;
use micrinf_engine_cuda::muse::params::{DenseP, RotP};
use micrinf_engine_cuda::muse::weights::Lin;

use crate::common::Rng;

fn gpu() -> Option<Gpu> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("skipped: no CUDA device");
        return None;
    }
    Some(Gpu::open().unwrap())
}

fn words(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| rng.u() as u32).collect()
}

/// The staged words of a format from random stored words, and the CPU code of (row, column).
struct Matrix {
    gpu_words: Vec<u32>,
    code: Box<dyn Fn(usize, usize) -> i8>,
}

fn matrix(rng: &mut Rng, f: Format, n: usize, k: usize) -> Matrix {
    let segs = k / 128;
    let nw = f.words();
    match f {
        Format::Trellis(bits) => {
            // the base layout [n / 4][nw][4][segs]
            let w = words(rng, n * segs * nw);
            let staged = codes::stage_trellis(&w, n, segs, nw);
            let code = move |r: usize, c: usize| {
                let seg: Vec<u32> = (0..nw).map(|i| w[(((r / 4) * nw + i) * 4 + r % 4) * segs + c / 128]).collect();
                codes::trellis_code(&seg, bits, c % 128)
            };
            Matrix { gpu_words: staged, code: Box::new(code) }
        }
        Format::C8 => {
            let w = words(rng, n * segs * nw);
            let staged = codes::stage_trellis(&w, n, segs, nw);
            let code = move |r: usize, c: usize| {
                let seg: Vec<u32> = (0..nw).map(|i| w[(((r / 4) * nw + i) * 4 + r % 4) * segs + c / 128]).collect();
                codes::trellis_code(&seg, 1024, c % 128)
            };
            Matrix { gpu_words: staged, code: Box::new(code) }
        }
        Format::X1(nw) => {
            // the pack stores the level indices z [n][k] (here those of random words); the loader packs and stages them
            let w = words(rng, n * segs * nw);
            let z: Vec<u8> =
                (0..n * k).map(|i| codes::x1_index(nw, &w[(i / 128) * nw..][..nw], i % 128) as u8).collect();
            let staged = codes::stage_x1(&z, n, k, nw);
            let code = move |r: usize, c: usize| codes::x1_code(nw, &w[(r * segs + c / 128) * nw..][..nw], c % 128);
            Matrix { gpu_words: staged, code: Box::new(code) }
        }
        _ => {
            // the pack's layout [n][segs][nw]
            let w = words(rng, n * segs * nw);
            let fm = codes::fm_permute(&w, n, segs, f);
            let code = move |r: usize, c: usize| {
                let at = (r * segs + c / 128) * nw;
                codes::pack_codes(&w[at..at + nw], f, (c % 128) / 4)[c % 4]
            };
            Matrix { gpu_words: fm, code: Box::new(code) }
        }
    }
}

const FORMATS: [Format; 13] = [
    Format::X1(9),
    Format::X1(11),
    Format::X1(14),
    Format::Trellis(256),
    Format::Trellis(320),
    Format::Trellis(640),
    Format::C8,
    Format::FmT4(7),
    Format::FmT4(8),
    Format::FmT4(10),
    Format::FmN3f,
    Format::FmN3f2At35,
    Format::FmN3f2,
];

#[test]
fn muse_codes_match_the_references() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(11);
    for f in FORMATS.into_iter().chain([Format::FmT4(9), Format::FmT4(11), Format::Trellis(192)]) {
        let (n, k) = (64, 256);
        let m = matrix(&mut rng, f, n, k);
        let w = DevBuf::from_slice(&m.gpu_words).unwrap();
        let out = DevBuf::zeroed(n * k).unwrap();
        let p = DenseP { w: w.ptr, out: out.ptr, n: n as i32, k: k as i32, ..Default::default() };
        g.run(&format!("muse_codes_decode_{}", f.tag()), [(k / 128) as u32, (n / 32) as u32, 1], 32, 0, 0, &p).unwrap();
        g.sync().unwrap();
        let got: Vec<i8> = out.to_vec().unwrap();
        let mut bad = 0;
        for r in 0..n {
            for c in 0..k {
                bad += (got[r * k + c] != (m.code)(r, c)) as usize;
            }
        }
        assert_eq!(bad, 0, "{f:?}: {bad} of {} codes differ", n * k);
    }
}

fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16
}

#[test]
fn muse_products_are_exact_at_every_row_count() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(5);
    let ld = 128;
    let formats = [
        Format::X1(14),
        Format::Trellis(320),
        Format::C8,
        Format::FmT4(8),
        Format::FmT4(10),
        Format::FmN3f,
        Format::FmN3f2At35,
        Format::FmN3f2,
    ];
    for f in formats {
        for (si, (n, k)) in [(4096, 6656), (16384, 6656), (6656, 4096 * 3)].into_iter().enumerate() {
            let m = matrix(&mut rng, f, n, k);
            let w = DevBuf::from_slice(&m.gpu_words).unwrap();
            let scale: Vec<f32> = (0..n).map(|_| 0.01 + rng.f() * 0.02).collect();
            let sc = DevBuf::from_slice(&scale).unwrap();
            let x: Vec<i8> = (0..128 * k).map(|_| ((rng.u() % 255) as i32 - 127) as i8).collect();
            let pieces = k.div_ceil(6656);
            let steps: Vec<f32> = (0..6 * ld).map(|_| 0.001 + rng.f() * 0.01).collect();
            let xq = DevBuf::from_slice(&x).unwrap();
            let st = DevBuf::from_slice(&steps).unwrap();
            let lin = Lin { format: f, n, k, w: w.ptr, scale: sc.ptr, signs: 0, split16: false };
            let run = |rows: usize| -> Vec<u16> {
                let out = DevBuf::zeroed(rows * n * 2).unwrap();
                linear::run(&g, &lin, out.ptr, false, xq.ptr, st.ptr, ld, rows, 0).unwrap();
                g.sync().unwrap();
                out.to_vec().unwrap()
            };
            let all = run(128);
            // the CPU reference of rows 0 and 127: exact int sums per piece, fmaf of the steps in order
            for row in [0usize, 127] {
                for r in (0..n).step_by(n / 64) {
                    let mut acc = 0f32;
                    for p in 0..pieces {
                        let mut s: i64 = 0;
                        for c in p * 6656..((p + 1) * 6656).min(k) {
                            s += (m.code)(r, c) as i64 * x[row * k + c] as i64;
                        }
                        acc = (s as f32).mul_add(steps[p * ld + row], acc);
                    }
                    let want = bf16(acc * scale[r] * (1.0 / 32.0));
                    assert_eq!(all[row * n + r], want, "{f:?} {n} x {k}: row {row}, weight row {r}");
                }
            }
            // every row count for the formats of the 2.8- and 3.1-bit editions (one shape), the kernels' bounds for the rest
            let counts: Vec<usize> = if si == 0 && matches!(f, Format::X1(14) | Format::FmN3f2At35) {
                (1..128).collect()
            } else {
                vec![1, 2, 3, 4, 5, 8, 9, 16, 17, 33, 64, 65, 100]
            };
            for rows in counts {
                let got = run(rows);
                let bad = (0..rows * n).filter(|&i| got[i] != all[i]).count();
                assert_eq!(bad, 0, "{f:?} {n} x {k}: {bad} outputs at {rows} rows differ from the 128-row pass");
            }
        }
    }
}

#[test]
fn muse_rotations_agree() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(3);
    let k = 19968;
    let x: Vec<u16> = rng.vec(k, 1.0).into_iter().map(bf16_of).collect();
    let gate: Vec<u16> = rng.vec(k, 2.0).into_iter().map(bf16_of).collect();
    let signs: Vec<i8> = (0..k).map(|_| if rng.u() & 1 == 0 { 1 } else { -1 }).collect();
    let (xb, gb, sb) =
        (DevBuf::from_slice(&x).unwrap(), DevBuf::from_slice(&gate).unwrap(), DevBuf::from_slice(&signs).unwrap());
    let scratch = DevBuf::zeroed(k * 4).unwrap();
    let counters = DevBuf::zeroed(2 * 6 * 4).unwrap();
    let rotate = |name: &str, grid: [u32; 3], block: u32| -> (Vec<i8>, Vec<f32>) {
        let xq = DevBuf::zeroed(k).unwrap();
        let steps = DevBuf::zeroed(6 * 4).unwrap();
        let p = RotP {
            x: xb.ptr,
            g: gb.ptr,
            signs: sb.ptr,
            xq: xq.ptr,
            steps: steps.ptr,
            xr: scratch.ptr,
            amax: counters.ptr,
            cnt: counters.ptr + 24,
            k: k as i32,
            ld: 1,
            mode: 1,
            ..Default::default()
        };
        g.run(name, grid, block, 0, 0, &p).unwrap();
        g.sync().unwrap();
        (xq.to_vec().unwrap(), steps.to_vec().unwrap())
    };
    let warps = rotate("muse_rotate_warps", [3, 1, 1], 13 * 32);
    let split = rotate("muse_rotate_split", [(k / 512) as u32, 1, 1], 256);
    assert_eq!(warps.1[..3], split.1[..3], "the steps of the 3 pieces");
    assert_eq!(warps.0, split.0, "the codes");
}

fn bf16_of(x: f32) -> u16 {
    bf16(x)
}
