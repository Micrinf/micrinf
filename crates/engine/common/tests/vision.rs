// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The host side of image input against numbers of the original model's reference implementation
//! (tests/fixtures/vision.txt, made outside this repository): `smart_resize`, resize, normalisation and patches,
//! position table, the tower's rotary, the positions of a prompt.
use std::collections::HashMap;

use micrinf_engine_common::model::IMAGE_PAD;
use micrinf_engine_common::vision::image::patch_len;
use micrinf_engine_common::vision::*;

fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/vision.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let (k, v) = l.split_once(": ").unwrap();
            (k, v.split_whitespace().map(|x| x.parse().unwrap()).collect())
        })
        .collect()
}

fn close(a: &[f32], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((*x as f64 - y).abs() <= tol, "{what}[{i}]: {x} vs {y}");
    }
}

#[test]
fn smart_resize_matches_the_reference() {
    let f = fixtures();
    let rows = &f["smart_resize"];
    assert_eq!(rows.len() % 5, 0);
    for r in rows.chunks(5) {
        let limits = ImageLimits { min_pixels: MIN_IMAGE_PIXELS, max_pixels: r[2] as usize };
        let got = smart_resize(r[0] as usize, r[1] as usize, limits).unwrap();
        assert_eq!(got, (r[3] as usize, r[4] as usize), "{}x{} max {}", r[0], r[1], r[2]);
    }
    for r in f["smart_resize_small"].chunks(4) {
        let limits = ImageLimits { min_pixels: 1024, max_pixels: 1 << 20 };
        let got = smart_resize(r[0] as usize, r[1] as usize, limits).unwrap();
        assert_eq!(got, (r[2] as usize, r[3] as usize), "{}x{}", r[0], r[1]);
    }
    // the model's own limit is far above ours
    assert!(smart_resize(1000, 1, ImageLimits::default()).is_err(), "aspect ratio above 200");
    assert!(smart_resize(0, 5, ImageLimits::default()).is_err());
}

fn synth(h: usize, w: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                rgb[(y * w + x) * 3 + c] = ((x * 37 + y * 91 + c * 53 + ((x * y) % 17) * 5) % 256) as u8;
            }
        }
    }
    rgb
}

#[test]
fn resize_normalise_and_patches_match_the_reference() {
    let f = fixtures();
    for name in ["a", "b"] {
        let src = &f[format!("pix_{name}_src").as_str()];
        let (h, w, max) = (src[0] as usize, src[1] as usize, src[2] as usize);
        let limits = ImageLimits { min_pixels: 1024, max_pixels: max };
        let (rh, rw) = smart_resize(h, w, limits).unwrap();
        let size = &f[format!("pix_{name}_size").as_str()];
        assert_eq!((rh, rw), (size[0] as usize, size[1] as usize), "{name}");
        let rgb = synth(h, w);
        let resized = resize_rgb(&rgb, h, w, rh, rw).unwrap();
        // the reference may differ by one level where its own rounding falls the other way
        let want = &f[format!("pix_{name}_resized").as_str()];
        let (mut off, mut worst) = (0, 0f64);
        // (`b` has its first plane only)
        for (a, b) in resized.iter().zip(want) {
            let d = (*a as f64 - b).abs();
            worst = worst.max(d);
            off += (d > 0.0) as usize;
        }
        assert!(worst <= 1.0, "{name}: resize differs by {worst}");
        assert!(off * 20 <= want.len(), "{name}: {off} of {} values differ by one", resized.len());

        if name != "a" {
            continue;
        }
        // patches: from the reference's own resized values (exact), against its patches (first frame of each)
        let want_u8: Vec<u8> = want.iter().map(|&v| v as u8).collect();
        let norm = normalise(&want_u8);
        let p = patchify(&norm, rh, rw, 2).unwrap();
        let ref_patches = &f[format!("pix_{name}_patches").as_str()];
        let ref_norm: Vec<f64> = ref_patches.iter().map(|v| (v - 127.5) / 127.5).collect();
        assert_eq!(p.grid, Grid::of_pixels(rh, rw));
        let l2 = patch_len(2);
        let first_frames: Vec<f32> = (0..p.grid.patches())
            .flat_map(|n| (0..3).flat_map(move |c| (0..256).map(move |i| (n, c, i))))
            .map(|(n, c, i)| p.data[n * l2 + c * 512 + i])
            .collect();
        close(&first_frames, &ref_norm, 1e-6, &format!("{name} patches"));
        // one frame per patch: the first frame of each (channel) of the two-frame layout
        let q = patchify(&norm, rh, rw, 1).unwrap();
        let (l1, l2) = (patch_len(1), patch_len(2));
        for n in 0..p.grid.patches() {
            for c in 0..3 {
                let a = &q.data[n * l1 + c * 256..][..256];
                let b = &p.data[n * l2 + c * 512..][..256];
                let b2 = &p.data[n * l2 + c * 512 + 256..][..256];
                assert_eq!(a, b);
                assert_eq!(a, b2, "the two frames are the same image");
            }
        }
        // the normalised first row
        let first = &f[format!("pix_{name}_norm_first_row").as_str()];
        let row: Vec<f32> = (0..3).flat_map(|c| norm[c * rh * rw..][..8].to_vec()).collect();
        close(&row, first, 1e-6, "first row");
    }
}

#[test]
fn position_table_matches_the_reference() {
    let f = fixtures();
    for name in ["a", "b", "c", "d"] {
        let g = &f[format!("interp_{name}_grid").as_str()];
        let grid = Grid { h: g[0] as usize, w: g[1] as usize };
        let t = position_taps(grid);
        let pos = patch_positions(grid);
        let (idx, w, vpos) = (
            &f[format!("interp_{name}_idx").as_str()],
            &f[format!("interp_{name}_w").as_str()],
            &f[format!("vpos_{name}").as_str()],
        );
        let keep: Vec<usize> =
            if name == "d" { vec![0, 1, 2, 3, 4, 5, 100, 1000, 2303] } else { (0..grid.patches()).collect() };
        assert_eq!(idx.len(), keep.len() * 4);
        for (k, &n) in keep.iter().enumerate() {
            let got: Vec<f64> = t.index[n].iter().map(|&v| v as f64).collect();
            assert_eq!(got, idx[k * 4..][..4], "{name} patch {n} taps");
            close(&t.weight[n], &w[k * 4..][..4], 1e-6, &format!("{name} patch {n} weights"));
            assert_eq!([pos[n][0] as f64, pos[n][1] as f64], vpos[k * 2..][..2], "{name} patch {n} position");
            let s: f32 = t.weight[n].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "weights sum to one");
        }
    }
}

#[test]
fn vision_rope_matches_the_reference() {
    let f = fixtures();
    close(&vision_inv_freq(), &f["vrope_inv_freq"], 1e-7, "inverse frequencies");
    for (name, grid) in [("a", Grid { h: 4, w: 6 })] {
        let r = vision_rope(grid);
        // the reference has 72 values per patch, the 36 twice (the fixture holds one of them)
        for (got, want, what) in [
            (&r.cos, &f[format!("vrope_{name}_cos").as_str()], "cos"),
            (&r.sin, &f[format!("vrope_{name}_sin").as_str()], "sin"),
        ] {
            assert_eq!(want.len(), grid.patches() * 36);
            for n in 0..grid.patches() {
                close(&got[n * 36..][..36], &want[n * 36..][..36], 2e-5, &format!("{name} {what} patch {n}"));
            }
        }
    }
}

#[test]
fn pads_per_image() {
    // 1024 x 1024 -> 4096 patches -> 1024 pads; 1920 x 1080 -> 1920 x 1088 -> 8160 patches -> 2040 pads
    let (h, w) =
        smart_resize(1024, 1024, ImageLimits { min_pixels: MIN_IMAGE_PIXELS, max_pixels: 16_777_216 }).unwrap();
    assert_eq!(Grid::of_pixels(h, w).pads(), 1024);
    let (h, w) =
        smart_resize(1080, 1920, ImageLimits { min_pixels: MIN_IMAGE_PIXELS, max_pixels: 16_777_216 }).unwrap();
    assert_eq!((h, w), (1088, 1920));
    assert_eq!(Grid::of_pixels(h, w).pads(), 2040);
    // the limit of this version: at most 1,536 rows
    for (h, w) in [(4096, 4096), (3000, 2000), (2160, 3840), (1500, 1100), (200, 5000)] {
        let (rh, rw) = smart_resize(h, w, ImageLimits::default()).unwrap();
        assert!(Grid::of_pixels(rh, rw).pads() <= 1536, "{h}x{w}");
    }
}

#[test]
fn mrope_angles_match_the_reference() {
    let f = fixtures();
    let inv = &f["mrope_inv_freq"];
    for k in 0..5 {
        let p = &f[format!("mrope_angles_{k}").as_str()];
        let angles = mrope_angles([p[0] as i32, p[1] as i32, p[2] as i32], 1e7);
        let (c, s) = (&f[format!("mrope_angles_{k}_cos").as_str()], &f[format!("mrope_angles_{k}_sin").as_str()]);
        // the angle is compared through its cos and sin: large angles lose float digits the same way in both
        let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
        let tol = if p[0] >= 1e5 { 3e-3 } else { 2e-4 }; // a position of 10^5 times a frequency: float digits
        close(&cos, &c[..32], tol, "cos");
        close(&sin, &s[..32], tol, "sin");
    }
    assert_eq!(inv.len(), 32);
}

fn segments_of(v: &[f64]) -> (Vec<Segment>, Vec<Grid>) {
    let (mut segs, mut grids) = (vec![], vec![]);
    for s in v.chunks(3) {
        if s[0] == 0.0 {
            segs.push(Segment::Text(s[1] as usize));
        } else {
            let g = Grid { h: s[1] as usize, w: s[2] as usize };
            let (h, w) = g.merged();
            segs.push(Segment::Image { h, w });
            grids.push(g);
        }
    }
    (segs, grids)
}

#[test]
fn prompt_positions_match_the_reference() {
    let f = fixtures();
    for name in ["text", "one", "two", "first", "last", "wide"] {
        let (segs, grids) = segments_of(&f[format!("rope_index_{name}_segments").as_str()]);
        let want = &f[format!("rope_index_{name}_positions").as_str()];
        let delta = f[format!("rope_index_{name}_delta").as_str()][0] as i32;
        let n = want.len() / 3;
        let p = segment_positions(&segs);
        assert_eq!(p.pos.len(), n, "{name}");
        for (i, pos) in p.pos.iter().enumerate() {
            let w = [want[i] as i32, want[n + i] as i32, want[2 * n + i] as i32];
            assert_eq!(*pos, w, "{name} token {i}");
        }
        assert_eq!(p.rope_delta, delta, "{name}");
        // the same from token ids
        let mut ids = vec![];
        for s in &segs {
            match *s {
                Segment::Text(k) => ids.extend(std::iter::repeat_n(7u32, k)),
                Segment::Image { h, w } => ids.extend(std::iter::repeat_n(IMAGE_PAD, h * w)),
            }
        }
        assert_eq!(prompt_positions(&ids, &grids).unwrap(), p, "{name}");
        // decoding goes on from the delta
        assert_eq!(decode_position(n, delta), p.pos.iter().flatten().copied().max().unwrap() + 1, "{name}");
    }
}

#[test]
fn prompts_without_images_are_unchanged() {
    let ids: Vec<u32> = (0..50).collect();
    let p = prompt_positions(&ids, &[]).unwrap();
    assert_eq!(p.rope_delta, 0);
    assert!(p.pos.iter().enumerate().all(|(i, q)| *q == [i as i32; 3]));
    assert_eq!(decode_position(50, 0), 50);
}

#[test]
fn prompt_positions_refuse_a_wrong_pad_count() {
    let g = Grid { h: 4, w: 4 }; // 4 pads
    let mut ids = vec![1u32, 2];
    ids.extend([IMAGE_PAD; 3]);
    assert!(prompt_positions(&ids, &[g]).is_err());
    ids.push(IMAGE_PAD);
    assert!(prompt_positions(&ids, &[g]).is_ok());
    assert!(prompt_positions(&ids, &[]).is_err());
    assert!(prompt_positions(&ids, &[g, g]).is_err());
}

#[test]
fn prepare_image_gives_the_grid_and_rows() {
    let rgb = synth(70, 100);
    let p = prepare_image(&rgb, 70, 100, ImageLimits::default(), 1).unwrap();
    // 70 x 100 is below the minimum of 65,536 pixels: scaled up to 224 x 320
    assert_eq!((p.grid.h * 16, p.grid.w * 16), (224, 320));
    assert_eq!(p.data.len(), p.grid.patches() * patch_len(1));
    assert!(p.data.iter().all(|v| (-1.0..=1.0).contains(v)));
}
