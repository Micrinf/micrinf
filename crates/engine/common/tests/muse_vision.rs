// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer's image preparation: the resize targets against the original processor's code (the table is made by
//! `tools/muse/vision_ref.py --sizes`, which runs that code), and the tables the tower reads.
use micrinf_engine_common::vision::muse_image::*;
use micrinf_engine_common::vision::muse_tables::*;

#[test]
fn thin_images_stay_within_the_token_limit() {
    for (h, w) in [(10000, 20), (200000, 1), (1, 200000)] {
        let (a, b) = smart_resize(h, w, MAX_TOKENS).unwrap();
        assert!(a > 0 && b > 0 && a * b <= MAX_TOKENS * (PATCH * MERGE).pow(2));
    }
}

#[test]
fn smart_resize_matches_the_processor() {
    let mut n = 0;
    for l in include_str!("fixtures/muse_resize.txt").lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let v: Vec<usize> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(smart_resize(v[0], v[1], v[2]).unwrap(), (v[3], v[4]), "{}x{} max {}", v[0], v[1], v[2]);
        n += 1;
    }
    assert!(n > 900);
}

#[test]
fn patches_are_raster_ordered_and_normalised() {
    let (h, w) = (56, 84);
    let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7 % 256) as u8).collect();
    let p = prepare_image(&rgb, h, w, MAX_TOKENS).unwrap();
    assert_eq!(p.grid, MuseGrid { h: 4, w: 6 });
    assert_eq!(p.grid.tokens(), 6);
    // patch (1, 2), channel 1, row 3, column 4
    let (y, x) = (14 + 3, 28 + 4);
    let want = ((rgb[(y * w + x) * 3 + 1] as f32 / 255.0) - 0.5) / 0.5;
    assert_eq!(p.data[(w / 14 + 2) * PATCH_VALUES + (14 + 3) * 14 + 4], want);
}

#[test]
fn windows_cover_every_patch_once() {
    let g = MuseGrid { h: 40, w: 70 };
    let win = windows(g);
    let mut seen = vec![false; g.patches()];
    for &i in &win.index {
        assert!(!seen[i as usize]);
        seen[i as usize] = true;
    }
    assert!(seen.iter().all(|&s| s));
    // 70 = 32 + 32 + 6 columns, 40 = 32 + 8 rows: six windows
    assert_eq!(win.bounds, [0, 1024, 2048, 2240, 2496, 2752, 2800]);
    // the first window is raster inside: row 1 follows row 0
    assert_eq!(&win.index[30..34], &[30, 31, 70, 71]);
}

#[test]
fn square_position_taps_are_the_table_resampled() {
    let t = position_taps(MuseGrid { h: 32, w: 32 });
    // a 32 x 32 grid is the table itself: every patch reads its own row with weight 1
    for i in 0..1024 {
        let k = (0..4).find(|&k| t.weight[i][k] > 0.5).unwrap();
        assert_eq!(t.index[i][k] as usize, i);
        assert!((t.weight[i][k] - 1.0).abs() < 1e-6, "{i}");
    }
}
