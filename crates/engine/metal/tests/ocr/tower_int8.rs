//! How well the tower's products take INT8 x INT8: ranges of every product's input and the error of an INT8 x INT8 product
//! (per-row activation scale, per-output-channel weight scale) without and with a rotation of the input (random signs and
//! a Hadamard transform in blocks of 128 along K), measured on the inputs the tower itself makes.
//!
//! `MICRINF_OCR_DIR=<model folder>` and `MICRINF_TOWER_RGB=<name>:<raw rgb file>:<height>:<width>[,...]`; skipped without.
use std::collections::BTreeMap;

use micrinf_engine_common::ocr::image::{prepare_image, LIMITS};
use micrinf_engine_metal::{ocr::VisionTower, weights::npy::f16_to_f32};

use crate::common;

/// x -> (H / sqrt 128) (signs * x) on every block of 128 values of `v` (K a multiple of 128).
fn rotate(v: &mut [f32], signs: &[f32]) {
    for (i, x) in v.iter_mut().enumerate() {
        *x *= signs[i % signs.len()];
    }
    for blk in v.chunks_mut(128) {
        let mut h = 1;
        while h < 128 {
            for i in (0..128).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (blk[j], blk[j + h]);
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
            h *= 2;
        }
        for x in blk.iter_mut() {
            *x *= 0.088_388_35;
        }
    }
}

/// Signs +-1 for `k` columns from a fixed generator.
fn signs(k: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..k)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (s >> 33) & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// Quantizes `row` to int8 with one scale (max / 127); returns the scale.
fn quant_row(row: &[f32], q: &mut [i8]) -> f32 {
    let m = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let s = if m > 0.0 { m / 127.0 } else { 1.0 };
    for (d, x) in q.iter_mut().zip(row) {
        *d = (x / s).round().clamp(-127.0, 127.0) as i8;
    }
    s
}

#[derive(Default, Clone, Copy)]
struct Stat {
    colmax: f32,
    /// largest channel maximum over the median channel maximum
    spread: f32,
    crest_mean: f32,
    crest_max: f32,
    err_plain: f32,
    err_rot: f32,
}

fn measure(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize, kreal: usize, sg: &[f32]) -> Stat {
    // ranges of the input (real columns), plain and rotated
    let mut st = Stat::default();
    let mut xr = x.to_vec();
    for r in xr.chunks_mut(k) {
        rotate(r, sg);
    }
    let range = |m: &[f32]| {
        let mut col = vec![0f32; k];
        let (mut cs, mut cm) = (0f64, 0f32);
        for r in m.chunks(k).take(rows) {
            let mx = r.iter().fold(0f32, |a, b| a.max(b.abs()));
            let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / kreal as f64).sqrt() as f32;
            if rms > 0.0 {
                cs += (mx / rms) as f64;
                cm = cm.max(mx / rms);
            }
            for (c, v) in col.iter_mut().zip(r) {
                *c = c.max(v.abs());
            }
        }
        let mut sorted: Vec<f32> = col[..kreal].to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (sorted[kreal - 1], sorted[kreal - 1] / sorted[kreal / 2].max(1e-6), (cs / rows as f64) as f32, cm)
    };
    let (cmax, spread, cmean, cm) = range(x);
    st.colmax = cmax;
    st.spread = spread;
    st.crest_mean = cmean;
    st.crest_max = cm;
    // the product's error on up to 48 spread rows, all outputs
    let take: Vec<usize> = (0..48.min(rows)).map(|i| i * rows / 48.min(rows)).collect();
    let mut wr = w.to_vec();
    for r in wr.chunks_mut(k) {
        rotate(r, sg);
    }
    let err = |xs: &[f32], ws: &[f32]| {
        // weights per output channel
        let mut qw = vec![0i8; n * k];
        let sw: Vec<f32> = (0..n).map(|c| quant_row(&ws[c * k..][..k], &mut qw[c * k..][..k])).collect();
        let (mut e2, mut y2) = (0f64, 0f64);
        let mut qx = vec![0i8; k];
        for &r in &take {
            let row = &xs[r * k..][..k];
            let sx = quant_row(row, &mut qx);
            for c in 0..n {
                let acc: i32 = qx.iter().zip(&qw[c * k..][..k]).map(|(a, b)| *a as i32 * *b as i32).sum();
                let yq = acc as f64 * sx as f64 * sw[c] as f64;
                // reference from the unrotated values (the rotation is orthogonal: the same product)
                let y: f64 = x[r * k..][..k].iter().zip(&w[c * k..][..k]).map(|(a, b)| *a as f64 * *b as f64).sum();
                e2 += (yq - y).powi(2);
                y2 += y * y;
            }
        }
        (e2 / y2).sqrt() as f32
    };
    st.err_plain = err(x, w);
    st.err_rot = err(&xr, &wr);
    st
}

#[test]
fn tower_int8_ranges_and_errors() {
    use micrinf_engine_common::vision::Patches;
    let (Some(dir), Ok(list)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var("MICRINF_TOWER_RGB")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_TOWER_RGB not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, std::path::Path::new(&dir)).unwrap();
    for item in list.split(',') {
        let parts: Vec<&str> = item.rsplitn(3, ':').collect();
        let (w, h): (usize, usize) = (parts[0].parse().unwrap(), parts[1].parse().unwrap());
        let (name, file) = parts[2].split_once('=').unwrap();
        let bytes = std::fs::read(file).unwrap();
        let patches: Patches = prepare_image(&bytes, h, w, LIMITS).unwrap();
        let caps = tower.probe(&patches).unwrap();
        println!("== {name}: {} patches", patches.grid.patches());
        let mut by: BTreeMap<&str, Vec<(usize, Stat)>> = BTreeMap::new();
        for c in &caps {
            let rd = |b: &micrinf_engine_metal::device::gpu::Buffer, len: usize| -> Vec<f32> {
                b.to_vec::<u16>()[..len].iter().map(|v| f16_to_f32(*v)).collect()
            };
            let rows_alloc = c.x.len() / 2 / c.k;
            let x = rd(&c.x, rows_alloc * c.k);
            let wt = rd(&c.w, c.n * c.k);
            // real columns of the padded products
            let kreal = if c.k == 4352 { 4304 } else { c.k };
            let sg = signs(c.k, 7 + c.k as u64);
            // output rows beyond the real ones (padding of fc1) carry zero weights
            let nreal = if c.n == 4352 { 4304 } else { c.n };
            let st = measure(&x, c.rows, c.k, &wt[..nreal * c.k], nreal, kreal, &sg);
            by.entry(c.name).or_default().push((c.block, st));
        }
        println!(
            "{:8} {:>9} {:>8} {:>9} {:>9} | {:>8} {:>8}   (over blocks: max / worst block)",
            "product", "colmax", "spread", "crest", "crest max", "err plain", "err rot"
        );
        for (name, v) in &by {
            let m = |f: fn(&Stat) -> f32| v.iter().map(|(_, s)| f(s)).fold(0f32, f32::max);
            let mean = |f: fn(&Stat) -> f32| v.iter().map(|(_, s)| f(s)).sum::<f32>() / v.len() as f32;
            let worst = |f: fn(&Stat) -> f32| v.iter().max_by(|a, b| f(&a.1).partial_cmp(&f(&b.1)).unwrap()).unwrap().0;
            println!(
                "{name:8} {:9.1} {:8.1} {:9.1} {:9.1} | {:7.3} % {:7.3} %   mean err {:.3} % / {:.3} %; worst block plain {} rot {}",
                m(|s| s.colmax),
                m(|s| s.spread),
                mean(|s| s.crest_mean),
                m(|s| s.crest_max),
                m(|s| s.err_plain) * 100.0,
                m(|s| s.err_rot) * 100.0,
                mean(|s| s.err_plain) * 100.0,
                mean(|s| s.err_rot) * 100.0,
                worst(|s| s.err_plain),
                worst(|s| s.err_rot)
            );
        }
    }
}

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    let (mut e, mut s) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        e += ((*x - *y) as f64).powi(2);
        s += (*y as f64).powi(2);
    }
    (e / s.max(1e-30)).sqrt() as f32
}

/// The INT8 x INT8 tower against the fp16 tower: every product's output (before its bias) by block and the rows the tower
/// gives the language model. `MICRINF_OCR_DIR`, `MICRINF_TOWER_RGB` as above.
#[test]
fn tower_int8_against_fp16() {
    let (Some(dir), Ok(list)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var("MICRINF_TOWER_RGB")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_TOWER_RGB not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let dir = std::path::Path::new(&dir);
    let fp = VisionTower::open(&gpu, dir).unwrap();
    let t = std::time::Instant::now();
    let q8 = VisionTower::open_with(&gpu, dir, true).unwrap();
    println!("int8 tower opened in {:.1} s", t.elapsed().as_secs_f64());
    for item in list.split(',') {
        let parts: Vec<&str> = item.rsplitn(3, ':').collect();
        let (w, h): (usize, usize) = (parts[0].parse().unwrap(), parts[1].parse().unwrap());
        let (name, file) = parts[2].split_once('=').unwrap();
        let patches = prepare_image(&std::fs::read(file).unwrap(), h, w, LIMITS).unwrap();
        let (a, b) = (fp.probe(&patches).unwrap(), q8.probe(&patches).unwrap());
        assert_eq!(a.len(), b.len());
        let mut by: BTreeMap<&str, Vec<(usize, f32)>> = BTreeMap::new();
        for (ca, cb) in a.iter().zip(&b) {
            let rd = |c: &micrinf_engine_metal::qwen4::vision::Capture| -> Vec<f32> {
                c.y.as_ref().unwrap().to_vec::<u16>()[..c.rows * c.n].iter().map(|v| f16_to_f32(*v)).collect()
            };
            by.entry(ca.name).or_default().push((ca.block, rel_rms(&rd(cb), &rd(ca))));
        }
        println!(
            "== {name}: {} patches; product output error int8 vs fp16 (accumulated through the blocks)",
            patches.grid.patches()
        );
        for (p, v) in &by {
            let mean = v.iter().map(|x| x.1).sum::<f32>() / v.len() as f32;
            let (wb, wv) = v.iter().fold((0, 0f32), |m, x| if x.1 > m.1 { *x } else { m });
            println!(
                "  {p:8} mean {:.3} %  worst {:.3} % (block {wb})  last block {:.3} %",
                mean * 100.0,
                wv * 100.0,
                v.last().unwrap().1 * 100.0
            );
        }
        let (ra, rb) = (fp.run(&patches).unwrap(), q8.run(&patches).unwrap());
        let rd = |r: &micrinf_engine_metal::qwen4::vision::ImageRows| -> Vec<f32> {
            r.buf.to_vec::<u16>()[..r.rows * 1024].iter().map(|v| f16_to_f32(*v)).collect()
        };
        println!("  tower output rows: error {:.3} %", rel_rms(&rd(&rb), &rd(&ra)) * 100.0);
    }
}

/// Open times, GPU memory and run times of the fp16 and the INT8 x INT8 tower, alternating (`MICRINF_TOWER_RUNS` runs of
/// each per image, default 7; best and median in ms). The weight cache is a temporary folder: the first open of each
/// tower builds it, the second reads it. `MICRINF_OCR_DIR`, `MICRINF_TOWER_RGB` as above.
#[test]
fn tower_int8_time_and_memory() {
    use micrinf_engine_metal::ocr::set_weight_cache;
    let (Some(dir), Ok(list)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var("MICRINF_TOWER_RGB")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_TOWER_RGB not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let dir = std::path::Path::new(&dir);
    let cache = std::env::temp_dir().join(format!("micrinf-tower-int8-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    set_weight_cache(Some(cache.clone()));
    let open = |int8: bool| {
        let before = gpu.allocated_bytes();
        let t = std::time::Instant::now();
        let tower = VisionTower::open_with(&gpu, dir, int8).unwrap();
        (tower, t.elapsed().as_secs_f64(), (gpu.allocated_bytes() - before) as f64 / 1e6)
    };
    let (mut fp, mut q8) = (None, None);
    for round in ["first open (builds the cache)", "second open (from the cache)"] {
        // (the earlier towers stay alive: the memory delta of each open is its own)
        let (t, s, mb) = open(false);
        println!("fp16 tower, {round}: {s:.2} s, +{mb:.0} MB GPU memory");
        fp = Some(t);
        let (t, s, mb) = open(true);
        println!("int8 tower, {round}: {s:.2} s, +{mb:.0} MB GPU memory");
        q8 = Some(t);
    }
    for f in std::fs::read_dir(&cache).unwrap().flatten() {
        println!("cache file {:?}: {:.0} MB", f.file_name(), f.metadata().unwrap().len() as f64 / 1e6);
    }
    let (fp, q8) = (fp.unwrap(), q8.unwrap());
    let runs: usize = std::env::var("MICRINF_TOWER_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    for item in list.split(',') {
        let parts: Vec<&str> = item.rsplitn(3, ':').collect();
        let (w, h): (usize, usize) = (parts[0].parse().unwrap(), parts[1].parse().unwrap());
        let (name, file) = parts[2].split_once('=').unwrap();
        let patches = prepare_image(&std::fs::read(file).unwrap(), h, w, LIMITS).unwrap();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        fp.run(&patches).unwrap();
        q8.run(&patches).unwrap();
        for _ in 0..runs {
            let t = std::time::Instant::now();
            fp.run(&patches).unwrap();
            a.push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            q8.run(&patches).unwrap();
            b.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let st = |v: &mut Vec<f64>| {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            (v[0], v[v.len() / 2])
        };
        let (a, b) = (st(&mut a), st(&mut b));
        println!(
            "{name} ({} patches): fp16 best {:.0} median {:.0} ms | int8 best {:.0} median {:.0} ms | best ratio {:.2}",
            patches.grid.patches(),
            a.0,
            a.1,
            b.0,
            b.1,
            a.0 / b.0
        );
    }
    set_weight_cache(None);
    let _ = std::fs::remove_dir_all(&cache);
}
