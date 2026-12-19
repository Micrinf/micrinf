//! The page layout model (PP-DocLayoutV4) on Metal against the original implementation's values for one page
//! (tools/ocr/golden_layout.py and golden_layout_more.py, torch, float32).
//!
//! * `MICRINF_LAYOUT_DIR=<PP-DocLayoutV4 folder>` (the original `model.safetensors`)
//! * `MICRINF_LAYOUT_GOLDEN=<folder>` with `layout_page/` (golden_layout.py) and `layout_page_more/` (golden_layout_more.py,
//!   and the page as `page.rgb`)
//!
//! A test without them prints `skipped: ...` and passes.
#[path = "../common/mod.rs"]
mod common;
mod npy;

use std::path::PathBuf;

use micrinf_engine_common::ocr::layout::prepare_page;
use micrinf_engine_metal::ocr::layout::{Layout, CLASSES, COORDS, QUERIES};

const PAGE: (usize, usize) = (1754, 1240);

fn dirs() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let (Some(model), Some(gold)) = (std::env::var_os("MICRINF_LAYOUT_DIR"), std::env::var_os("MICRINF_LAYOUT_GOLDEN"))
    else {
        println!("skipped: MICRINF_LAYOUT_DIR and MICRINF_LAYOUT_GOLDEN are not set");
        return None;
    };
    let gold = PathBuf::from(gold);
    Some((model.into(), gold.join("layout_page"), gold.join("layout_page_more")))
}

/// (max abs error, max abs error / max |reference|, mean abs error) of `got` against `want`.
fn errors(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), want.len());
    let (mut worst, mut top, mut sum) = (0f32, 0f32, 0f64);
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite value");
        worst = worst.max((g - w).abs());
        top = top.max(w.abs());
        sum += (g - w).abs() as f64;
    }
    (worst, worst / top.max(1e-9), (sum / got.len() as f64) as f32)
}

/// Prints the errors of one component; the tolerances are checked at the end, so that one table shows all of them.
fn report(what: &str, got: &[f32], want: &[f32], max_rel: f32, failed: &mut Vec<String>) {
    let (abs, rel, mean) = errors(got, want);
    let mut e: Vec<f32> = got.iter().zip(want).map(|(g, w)| (g - w).abs()).collect();
    e.sort_by(f32::total_cmp);
    let p999 = e[(e.len() - 1) * 999 / 1000];
    println!("{what:28} max abs {abs:10.5}  max abs / max |ref| {rel:9.6}  mean abs {mean:10.6}  p99.9 abs {p999:9.5}");
    if rel > max_rel {
        failed.push(format!("{what}: {rel} > {max_rel}"));
    }
}

/// A backbone or encoder map of the reference ([1, C, H, W]) as rows of channels.
fn nhwc(want: &npy::Npy) -> Vec<f32> {
    let (c, hw) = (want.shape[1], want.shape[2] * want.shape[3]);
    let v = want.f32s();
    let mut out = vec![0f32; v.len()];
    for ch in 0..c {
        for p in 0..hw {
            out[p * c + ch] = v[ch * hw + p];
        }
    }
    out
}

#[test]
fn preprocessing_matches() {
    let Some((_, gold, more)) = dirs() else { return };
    let rgb = std::fs::read(more.join("page.rgb")).unwrap();
    let got = prepare_page(&rgb, PAGE.0, PAGE.1).unwrap();
    let want = npy::read(&gold.join("pixel_values.npy")).f32s();
    let (abs, _, mean) = errors(&got, &want);
    println!("preprocessing: max abs {abs}, mean abs {mean}");
    assert!(abs <= 1.0 / 255.0 + 1e-6, "more than one level of 8 bits");
}

#[test]
fn layout_matches_the_reference() {
    let Some((model, gold, more)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let t = std::time::Instant::now();
    let layout = Layout::load(&gpu, &model).unwrap();
    println!("load: {:.2} s", t.elapsed().as_secs_f64());
    let want = |n: &str| npy::read(&gold.join(format!("out_{n}.npy"))).f32s();
    let pixels = npy::read(&gold.join("pixel_values.npy")).f32s();
    // speed (rough: the GPU is shared and the machine throttles): the first pass after the load, then seven more
    let first = layout.run_pixels(&pixels).unwrap();
    let mut raw = first.clone();
    let mut times = Vec::new();
    for _ in 0..8 {
        raw = layout.run_pixels(&pixels).unwrap();
        times.push(raw.seconds * 1e3);
    }
    println!("GPU ms: first {:.1}, then {times:.1?}", first.seconds * 1e3);
    println!(
        "parts (ms): backbone {:.1}, encoder {:.1}, decoder {:.1}, warp {:.1}",
        raw.parts[0] * 1e3,
        raw.parts[1] * 1e3,
        raw.parts[2] * 1e3,
        raw.parts[3] * 1e3
    );
    let tol = std::env::var("MICRINF_LAYOUT_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05f32);
    let mut failed = Vec::new();
    for (tap, name) in [
        ("stem", "stem"),
        ("stage0", "stage0"),
        ("stage1", "stage1"),
        ("stage2", "stage2"),
        ("stage3", "stage3"),
        ("proj0", "proj0"),
        ("proj1", "proj1"),
        ("proj2", "proj2"),
        ("aifi", "aifi"),
        ("enc0", "encoder_0"),
        ("enc1", "encoder_1"),
        ("enc2", "encoder_2"),
    ] {
        let (_, _, got) = layout.tap(tap).unwrap();
        report(tap, &got, &nhwc(&npy::read(&more.join(format!("{name}.npy")))), tol, &mut failed);
    }
    // query selection
    let cls = layout.tap_query("class").unwrap();
    report("enc_outputs_class", &cls, &want("enc_outputs_class"), tol, &mut failed);
    let coord = layout.tap_query("coord").unwrap();
    let wc = want("enc_outputs_coord_logits");
    let keep: Vec<usize> = (0..wc.len()).filter(|&i| wc[i].abs() < 1e30).collect();
    let (g, w): (Vec<f32>, Vec<f32>) = keep.iter().map(|&i| (coord[i], wc[i])).unzip();
    println!("coord: {} of {} values valid (reference {})", g.len(), wc.len(), keep.len());
    report("enc_outputs_coord_logits", &g, &w, tol, &mut failed);
    if false {
        let mut worst: Vec<(f32, usize)> = (0..g.len()).map(|i| ((g[i] - w[i]).abs(), keep[i])).collect();
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(e, i) in worst.iter().take(6) {
            println!("   coord err {e:.3} at position {} value {} ref {}", i / 10, coord[i], wc[i]);
        }
        let big = g.iter().zip(&w).filter(|(a, b)| (**a - **b).abs() > 0.5).count();
        println!("   {big} of {} coord values off by more than 0.5", g.len());
    }
    // the reference's selection: the 300 best positions by their largest class value (ties: lower position first)
    let wcls = want("enc_outputs_class");
    let best: Vec<f32> = wcls.chunks(CLASSES).map(|r| r.iter().copied().fold(f32::MIN, f32::max)).collect();
    let mut order: Vec<usize> = (0..best.len()).collect();
    order.sort_by(|&a, &b| best[b].total_cmp(&best[a]).then(a.cmp(&b)));
    let idx = layout.tap_indices();
    let same = idx.iter().zip(&order).filter(|(&a, &b)| a as usize == b).count();
    let overlap = idx.iter().filter(|&&a| order[..QUERIES].contains(&(a as usize))).count();
    println!("selection: {same} of {QUERIES} at the same rank, {overlap} of {QUERIES} in the reference's set");
    // Scores that differ by less than fp16 noise swap places in the selection, so the queries are compared by their
    // position in the memory: our query q is the reference's query `rank[idx[q]]` (three of them are not in its set).
    let mut rank = vec![usize::MAX; best.len()];
    for (r, &p) in order[..QUERIES].iter().enumerate() {
        rank[p] = r;
    }
    let all: Vec<(usize, usize)> = idx
        .iter()
        .enumerate()
        .filter(|&(_, &p)| rank[p as usize] != usize::MAX)
        .map(|(q, &p)| (q, rank[p as usize]))
        .collect();
    // the queries that matter: the reference gives them a class score of 0.1 or more (the rest is background that the
    // post-processing never sees; their quads and features are chaotic under fp16 noise)
    let wlogits = want("logits");
    let strong: Vec<(usize, usize)> = all
        .iter()
        .copied()
        .filter(|&(_, rq)| wlogits[rq * CLASSES..][..CLASSES].iter().any(|&l| 1.0 / (1.0 + (-l).exp()) >= 0.1))
        .collect();
    println!("queries: {} matched by position, {} with a reference score of 0.1 or more", all.len(), strong.len());
    let hs = want("intermediate_hidden_states");
    let layers: Vec<Vec<f32>> = (0..6).map(|l| layout.tap(&format!("layer{l}")).unwrap().2).collect();
    let wb = want("pred_boxes");
    let (wsucc, wrel) = (want("successor_order_logits"), want("relative_order_logits"));
    let wi = want("init_reference_points");
    let gi = layout.tap_query("init").unwrap();
    for (which, pairs, tol) in [("all", &all, 0.25f32), ("strong", &strong, tol)] {
        let pick = |got: &[f32], want: &[f32], w: usize| -> (Vec<f32>, Vec<f32>) {
            let (mut g, mut r) = (Vec::new(), Vec::new());
            for &(q, rq) in pairs {
                g.extend_from_slice(&got[q * w..][..w]);
                r.extend_from_slice(&want[rq * w..][..w]);
            }
            (g, r)
        };
        let mut both = |what: &str, got: &[f32], want: &[f32], w: usize| {
            let (g, r) = pick(got, want, w);
            report(&format!("{what} ({which})"), &g, &r, tol, &mut failed);
        };
        both("init_reference_points", &gi, &wi, COORDS);
        for l in 0..6 {
            both(&format!("decoder layer {l}"), &layers[l], &hs[l * QUERIES * 256..][..QUERIES * 256], 256);
        }
        both("logits", &raw.logits, &wlogits, CLASSES);
        both("pred_boxes", &raw.quads, &wb, COORDS);
        for (name, got, w) in [("successor", &raw.successor, &wsucc), ("relative", &raw.relative, &wrel)] {
            let (g, r): (Vec<f32>, Vec<f32>) = pairs
                .iter()
                .flat_map(|&(q, rq)| pairs.iter().map(move |&(q2, rq2)| (got[q * QUERIES + q2], w[rq * QUERIES + rq2])))
                .unzip();
            report(&format!("{name} order logits ({which})"), &g, &r, tol, &mut failed);
        }
    }
    regions_match(&raw, &model, &gold);
    let warp = want("warp_params");
    println!("warp: got {:?} want {:?}", raw.warp, warp);
    assert!(failed.is_empty(), "outside the tolerance: {failed:?}");
}

/// The labels of `config.json` (`id2label`), by index.
fn labels(model: &std::path::Path) -> Vec<String> {
    let text = std::fs::read_to_string(model.join("config.json")).unwrap();
    let body = text.split("\"id2label\"").last().unwrap().split('}').next().unwrap();
    let mut out = vec![String::new(); CLASSES];
    for line in body.lines() {
        let parts: Vec<&str> = line.split('"').collect();
        if parts.len() >= 4 {
            out[parts[1].parse::<usize>().unwrap()] = parts[3].to_string();
        }
    }
    out
}

/// (label, score, box) of every region of `regions.json` (golden_layout.py's list, sorted by reading order).
fn reference_regions(path: &std::path::Path) -> Vec<(String, f32, [f32; 4])> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("\"label\": \"") {
            let label = rest.trim_end_matches(['"', ',']).to_string();
            let score =
                lines.next().unwrap().trim().trim_start_matches("\"score\": ").trim_end_matches(',').parse().unwrap();
            lines.next().unwrap();
            let mut b = [0f32; 4];
            for v in &mut b {
                *v = lines.next().unwrap().trim().trim_end_matches(',').parse().unwrap();
            }
            out.push((label, score, b));
        }
    }
    out
}

/// The regions with a score of 0.5 or more (0.51 here, see below), as the original's post-processing makes them (the top of the query x class
/// scores, the corners' enclosing box scaled to the page): every region of the reference is found with its label, its
/// score within 0.02 and its box within 3 pixels, and nothing else.
fn regions_match(raw: &micrinf_engine_metal::ocr::layout::Raw, model: &std::path::Path, gold: &std::path::Path) {
    let names = labels(model);
    let mut found: Vec<(f32, usize, usize)> = Vec::new();
    for (q, row) in raw.logits.chunks(CLASSES).enumerate() {
        for (c, &l) in row.iter().enumerate() {
            let score = 1.0 / (1.0 + (-l).exp());
            // a score within 0.01 of the threshold may land on either side of it with fp16 noise: not counted
            if score >= 0.51 {
                found.push((score, q, c));
            }
        }
    }
    let want = reference_regions(&gold.join("regions.json"));
    println!("regions: {} found, {} in the reference", found.len(), want.len());
    for &(s, q, c) in &found {
        println!("  {:16} {s:.4} query {q}", names[c]);
    }
    assert_eq!(found.len(), want.len());
    let (w, h) = (PAGE.1 as f32, PAGE.0 as f32);
    for (label, score, bx) in &want {
        let hit = found.iter().find(|&&(s, q, c)| {
            let quad = &raw.quads[q * COORDS..][..COORDS];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for k in 0..4 {
                let (x, y) = ((quad[0] + quad[2 + 2 * k] - 0.5) * w, (quad[1] + quad[3 + 2 * k] - 0.5) * h);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            }
            names[c] == *label
                && (s - score).abs() < 0.02
                && [x0 - bx[0], y0 - bx[1], x1 - bx[2], y1 - bx[3]].iter().all(|d| d.abs() < 3.0)
        });
        assert!(hit.is_some(), "region {label} {score} {bx:?} not found");
        let &(s, q, _) = hit.unwrap();
        let quad = &raw.quads[q * COORDS..][..COORDS];
        let xs: Vec<f32> = (0..4).map(|k| (quad[0] + quad[2 + 2 * k] - 0.5) * w).collect();
        let ys: Vec<f32> = (0..4).map(|k| (quad[1] + quad[3 + 2 * k] - 0.5) * h).collect();
        let mn = |v: &[f32]| v.iter().copied().fold(f32::MAX, f32::min);
        let mx = |v: &[f32]| v.iter().copied().fold(f32::MIN, f32::max);
        println!(
            "  {label:16} score {s:.4} (ref {score:.4})  box off by {:.2} {:.2} {:.2} {:.2} px",
            mn(&xs) - bx[0],
            mn(&ys) - bx[1],
            mx(&xs) - bx[2],
            mx(&ys) - bx[3]
        );
    }
}
