//! Block verify passes (up to 8 rows: a DFlash2 anchor + 7 drafts, `Engine::set_verify_rows`) on the real model: the
//! greedy token after every row whose inputs are the greedy tokens equals the plain decode step's, and committing any
//! prefix (1..=8 rows, the first wrong draft at every position) continues exactly like plain decoding. With the
//! DFlash2 feature capture on, verify passes and prefill chunks capture the same rows of the same layers.
use micrinf_engine_metal::engine::{Engine, EngineOpts, VERIFY_BLOCK_ROWS};
use micrinf_engine_metal::npy::f16_to_f32;

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (i * 7919 + salt * 104729) % 20000).collect()
}

const CAPTURE: [usize; 5] = [20, 24, 28, 32, 36];

fn engine(dir: &std::path::Path) -> Engine {
    let mut o = EngineOpts::new(dir);
    o.capacity = 8192;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    e.set_verify_rows(VERIFY_BLOCK_ROWS).unwrap();
    e.set_capture(&CAPTURE).unwrap();
    e.enable_verify().unwrap();
    e
}

/// Feature rows of the last prefill / verify call as float.
fn features(e: &Engine) -> (usize, Vec<f32>) {
    let f = e.spec_features().expect("features captured");
    let n = f.rows * micrinf_engine_metal::dflash::FEAT;
    let all = f.buf.to_vec::<u16>();
    (f.pos0, all[f.offset / 2..f.offset / 2 + n].iter().map(|&h| f16_to_f32(h)).collect())
}

#[test]
fn block_verify_commits_like_decode_steps() {
    let Some(model) = crate::model() else { return };
    let mut e = engine(&model.dir);
    // dense attention (600 tokens) and sparse attention (> 2051 tokens)
    for (n, salt) in [(600, 1), (2300, 2)] {
        e.reset();
        let p = prompt(n, salt);
        let g0 = e.prefill(&p, &mut |_, _| {}).unwrap().step.token;
        let snap = e.snapshot();
        // plain greedy continuation
        let mut g = vec![g0];
        for _ in 0..20 {
            let t = e.step(*g.last().unwrap()).unwrap().token;
            g.push(t);
        }
        for keep in 1..=VERIFY_BLOCK_ROWS {
            e.restore(&snap);
            // [g0, g1 .. g7] with the draft at row `keep` wrong (keep = 8: all right)
            let mut ids: Vec<u32> = g[..VERIFY_BLOCK_ROWS].to_vec();
            if keep < VERIFY_BLOCK_ROWS {
                ids[keep] = if g[keep] == 1001 { 1002 } else { 1001 };
            }
            let t = e.spec_verify(&ids).unwrap();
            for r in 0..keep {
                assert_eq!(t[r], g[r + 1], "n {n} keep {keep}: row {r}");
            }
            let pos0 = e.pos;
            e.spec_commit(&ids, keep).unwrap();
            assert_eq!(e.pos, pos0 + keep);
            // continue plainly from the bonus token t[keep - 1] = g[keep]
            let mut cur = t[keep - 1];
            for (j, want) in g.iter().enumerate().skip(keep + 1).take(8) {
                cur = e.step(cur).unwrap().token;
                assert_eq!(cur, *want, "n {n} keep {keep}: token {j} after the commit");
            }
        }
        eprintln!("n {n}: commits of 1..={VERIFY_BLOCK_ROWS} rows continue like decode steps");
    }
}

/// relative L2 difference of feature slot `j` of rows `ra..ra + n` of `a` and `rb..` of `b`
fn rel(a: &[f32], ra: usize, b: &[f32], rb: usize, n: usize, ja: usize, jb: usize) -> f64 {
    let w = micrinf_engine_metal::dflash::FEAT;
    let (mut d, mut s) = (0f64, 0f64);
    for r in 0..n {
        for i in 0..2048 {
            let (x, y) = (a[(ra + r) * w + ja * 2048 + i] as f64, b[(rb + r) * w + jb * 2048 + i] as f64);
            d += (x - y).powi(2);
            s += y * y;
        }
    }
    (d / s).sqrt()
}

#[test]
fn verify_and_prefill_capture_the_same_rows() {
    let Some(model) = crate::model() else { return };
    let mut e = engine(&model.dir);
    let p = prompt(700, 7);
    let n0 = p.len() - 8;
    // V8: the last 8 tokens through one verify pass after a prefill of the first 692
    let _ = e.spec_prefill(&p[..n0]).unwrap();
    let _ = e.spec_verify(&p[n0..]).unwrap();
    let (vpos, v8) = features(&e);
    assert_eq!(vpos, n0);
    // V4 + V4: the same rows through two verify passes (rows are decode steps: bit-identical to V8)
    e.reset();
    let _ = e.spec_prefill(&p[..n0]).unwrap();
    let _ = e.spec_verify(&p[n0..n0 + 4]).unwrap();
    e.spec_commit(&p[n0..n0 + 4], 4).unwrap();
    let _ = e.spec_verify(&p[n0 + 4..]).unwrap();
    let (_, v4) = features(&e);
    // P8: the same 8 rows as a prefill chunk after the same 692
    e.reset();
    let _ = e.spec_prefill(&p[..n0]).unwrap();
    let _ = e.spec_prefill(&p[n0..]).unwrap();
    let (ppos, p8) = features(&e);
    assert_eq!(ppos, n0);
    // Verify rows are decode steps: bit-identical however the rows are split into passes. Prefill chunks and decode
    // steps are not (GEMM vs GEMV rounding): the captured rows agree to ~2e-3 (fp16 level) up to the first layer
    // where a row's router top-8 has a near-tie that the two roundings break differently; from there that row
    // (and, through attention, the later ones) follows other experts (~5e-2 .. 1.5e-1). On this prompt that
    // happens around layer 28; the same holds for v0.2.3's prefill vs decode logits (2.8e-2 apart on another
    // prompt). What the test pins down is that both paths capture the same tensor, row and layer: the matching
    // comparison is that difference, every shifted one (next row, neighbouring layer) is ~1.
    for j in 0..5 {
        let vv = rel(&v4, 0, &v8, 4, 4, j, j);
        let pv = rel(&p8, 0, &v8, 0, 8, j, j);
        let mut shifted = vec![rel(&p8, 1, &v8, 0, 7, j, j)];
        if j > 0 {
            shifted.push(rel(&p8, 0, &v8, 0, 8, j - 1, j));
        }
        if j < 4 {
            shifted.push(rel(&p8, 0, &v8, 0, 8, j + 1, j));
        }
        let near = shifted.iter().cloned().fold(f64::INFINITY, f64::min);
        eprintln!(
            "slot {j} (layer {}): verify 4+4 vs 8 {vv:.1e}; prefill vs verify {pv:.2e}; shifted >= {near:.2e}",
            CAPTURE[j]
        );
        assert_eq!(vv, 0.0, "slot {j}: verify rows are decode steps");
        // (how early a routing flip comes depends on the model: on the 3.8-bit model slots 0-1 stay at fp16 level,
        // on the 2.5-bit one layer 20 is already ~8e-2)
        assert!(pv < 0.3 && pv * 3.0 < near, "slot {j}: prefill {pv} vs shifted {near}");
    }
}
