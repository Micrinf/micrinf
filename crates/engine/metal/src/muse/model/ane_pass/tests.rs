use super::*;

#[test]
fn failed_pass_unblocks_both_producers_and_bounds_the_wait() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let runner = Runner::new(&Gpu::new()?, "muse-drain-test")?;
    // No job will signal completion. The drain must time out without faking it.
    assert!(!drain_products(&runner, true, 4, 8, 7, 1));
    assert_eq!((runner.inputs.value(), runner.weights.value(), runner.done.value()), (4, 8, 0));
    runner.done.signal(7);
    assert!(drain_products(&runner, true, 5, 9, 7, 1));
    assert_eq!((runner.inputs.value(), runner.weights.value()), (4, 8));
    Ok(())
}

/// The kernels that join a norm (and the residual) with the rotation give the bits of the kernels they replace: the new
/// residual, the steps and every code.
#[test]
fn joined_norm_and_rotation_match_the_kernels_apart() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    if !crate::device::choose::matrix_units(&gpu) {
        eprintln!("skipped: requires M5 or later");
        return Ok(());
    }
    let ops = crate::muse::kernels::Pipes::new(&gpu)?;
    let src = format!(
        "#define ROWS 256\n#define ANE_XW 1\n{}\n{}",
        crate::muse::kernels::TRELLIS_SRC,
        crate::muse::kernels::ANE_SRC
    );
    let lib = gpu.compile(&src)?;
    let pipe = |n: &str| gpu.pipeline(&lib, n);
    let (rotate, norm_rotate, norm_add_rotate) =
        (pipe("muse_ane_rotate")?, pipe("muse_ane_norm_rotate")?, pipe("muse_ane_norm_add_rotate")?);
    let (t, k) = (37usize, HIDDEN);
    let mut seed = 7u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    // bf16 values of a spread like the model's: a few large columns among small ones
    let mut bf16 = |scale: f32| -> Vec<u16> {
        (0..t * k)
            .map(|i| {
                let big = if i % 977 == 3 { 40.0 } else { 1.0 };
                ((next() * scale * big).to_bits() >> 16) as u16
            })
            .collect()
    };
    let (a, h0, x) = (bf16(3.0), bf16(8.0), bf16(5.0));
    let mut weights = |base: f32| -> Vec<f32> { (0..k).map(|_| base + next() * 0.5).collect() };
    let (wa, w) = (weights(1.0), weights(1.2));
    let signs: Vec<i8> = (0..k).map(|i| if (i * 2654435761usize) >> 7 & 1 == 0 { 1 } else { -1 }).collect();
    let b = |v: &[u16]| gpu.buffer_from(v);
    let (a, x, wa, w, signs) = (b(&a)?, b(&x)?, gpu.buffer_from(&wa)?, gpu.buffer_from(&w)?, gpu.buffer_from(&signs)?);
    let dims = gpu.buffer_from(&[t as u32, 0, k as u32, 0])?;
    let rot = gpu.buffer_from(&[k as u32, 0, k as u32])?;
    let (eps, add_eps) = (gpu.buffer_from(&[1e-5f32])?, gpu.buffer_from(&[1e-8f32])?);
    let out = || -> Result<(Buffer, Buffer, Buffer, Buffer)> {
        Ok((b(&h0)?, gpu.buffer(t * k * 2)?, gpu.buffer(t * 4)?, gpu.buffer(t * k)?))
    };
    // apart: norm_add, rms_norm, rotate; and rms_norm, rotate
    let (h1, xn, st1, c1) = out()?;
    let (_, xn2, st2, c2) = out()?;
    gpu.run(|e| {
        e.dispatch(
            &ops.norm_add,
            &[(&a).into(), (&wa).into(), (&h1).into(), (&dims).into(), (&add_eps).into()],
            [t * 256, 1, 1],
            [256, 1, 1],
        )?;
        e.dispatch(
            &ops.rms_norm,
            &[(&h1).into(), (&w).into(), (&xn).into(), (&dims).into(), (&eps).into()],
            [t * 256, 1, 1],
            [256, 1, 1],
        )?;
        e.dispatch(
            &rotate,
            &[(&xn).into(), (&signs).into(), (&st1).into(), (&c1).into(), (&rot).into()],
            [256, t, 1],
            [256, 1, 1],
        )?;
        e.dispatch(
            &ops.rms_norm,
            &[(&x).into(), (&w).into(), (&xn2).into(), (&dims).into(), (&eps).into()],
            [t * 256, 1, 1],
            [256, 1, 1],
        )?;
        e.dispatch(
            &rotate,
            &[(&xn2).into(), (&signs).into(), (&st2).into(), (&c2).into(), (&rot).into()],
            [256, t, 1],
            [256, 1, 1],
        )
    })?;
    // joined
    let (h3, _, st3, c3) = out()?;
    let (_, _, st4, c4) = out()?;
    gpu.run(|e| {
        let args = [
            (&a).into(),
            (&wa).into(),
            (&h3).into(),
            (&w).into(),
            (&signs).into(),
            (&st3).into(),
            (&c3).into(),
            (&dims).into(),
            (&add_eps).into(),
            (&eps).into(),
        ];
        e.dispatch(&norm_add_rotate, &args, [256, t, 1], [256, 1, 1])?;
        let args =
            [(&x).into(), (&w).into(), (&signs).into(), (&st4).into(), (&c4).into(), (&dims).into(), (&eps).into()];
        e.dispatch(&norm_rotate, &args, [256, t, 1], [256, 1, 1])
    })?;
    assert_eq!(h1.to_vec::<u16>(), h3.to_vec::<u16>(), "the residual");
    for (what, (st_a, c_a), (st_b, c_b)) in
        [("norm_add_rotate", (&st1, &c1), (&st3, &c3)), ("norm_rotate", (&st2, &c2), (&st4, &c4))]
    {
        assert_eq!(st_a.to_vec::<u32>(), st_b.to_vec::<u32>(), "{what}: steps");
        let (ca, cb) = (c_a.to_vec::<i8>(), c_b.to_vec::<i8>());
        assert!(ca.iter().any(|&v| v != 0), "{what}: codes all zero");
        assert_eq!(ca.iter().zip(&cb).filter(|(p, q)| p != q).count(), 0, "{what}: codes");
    }
    Ok(())
}

/// A decoding waits for the input of the product after the surface's last one, so it never fills a gap of the Neural Engine.
#[test]
fn decodes_wait_for_the_next_products_input() {
    let mut s = Starts::default();
    assert_eq!(s.after(0), 0);
    // product 1 (q / k / v), its input 1; 2 (o) waits for the attention, input 2; 3 (ffn gate) input 3
    for (n, ready) in [(1, 1), (2, 2), (3, 3), (4, 3)] {
        s.record(n, ready);
    }
    assert_eq!(s.after(1), 2, "the surface of q / k / v: once o can start");
    assert_eq!(s.after(3), 3);
    assert_eq!(s.after(4), 0, "the product after is not queued yet: no wait");
    for n in 5..100 {
        s.record(n, n);
    }
    assert_eq!(s.recent.len(), Starts::KEEP);
    assert_eq!(s.after(1), 0, "a product long gone: its input was signalled");
    assert_eq!(s.after(98), 99);
}

/// A decode or verify pass (16 rows or fewer) is the GPU's, whatever a table says (a table with an inflated GPU time must not
/// send it to a graph of seconds); a forced route is kept.
#[test]
fn small_passes_always_go_to_the_gpu() {
    let mut costs = builtin_costs("Apple M5");
    costs.gpu_16_s = 100.0;
    assert!(costs.one_pass(1).0.is_some(), "the table alone would send one token to the graph");
    for t in [1, 2, 8, MAX_ROWS] {
        assert!(!ane_wanted(&costs, None, t), "{t}");
    }
    assert!(ane_wanted(&costs, None, MAX_ROWS + 1));
    assert!(ane_wanted(&costs, Some(true), 1) && !ane_wanted(&costs, Some(false), 500));
}

#[test]
fn prompts_are_cut_into_graphs() {
    let costs = builtin_costs("Apple M5");
    let cut = |n| costs.cut(n, CHUNK);
    for n in [1, 16, 100, 170, 256, 257, 700, 1100, 2048, 2049, 2160, 3000, 4096, 7900, 20_000] {
        let c = cut(n);
        assert_eq!(c.iter().sum::<usize>(), n, "{n}: {c:?}");
        // only the last pass may leave rows of its graph empty
        for &t in &c[..c.len() - 1] {
            assert!(ROWS.contains(&t), "{n}: {c:?}");
        }
    }
    assert_eq!(cut(700), [700]);
    assert_eq!(cut(1900), [1900]);
    assert_eq!(cut(6144), [2048, 2048, 2048]);
    // a few tokens over a graph go to the GPU
    assert_eq!(cut(2060), [2048, 12]);
    assert_eq!(costs.one_pass(12).0, None);
}

// The unchanged 1024-row graph runs two 512-row blocks with W @ Xᵀ. Compare its prefix with the
// 256-row X @ W graph, including the raw halves before BF16 rounding can hide a difference.
#[test]
fn short_products_match_long_layout() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    if !crate::device::choose::matrix_units(&gpu) {
        eprintln!("skipped: requires M5 or later");
        return Ok(());
    }
    assert!(xw(256));
    assert!(!xw(512) && !xw(1024) && !xw(2048));
    let runner = Runner::new(&gpu, "muse-products-test")?;
    let mut job = 0;
    let mut run = |rows: usize| -> Result<Vec<Vec<u16>>> {
        let size = Sized::new(&gpu, rows)?;
        let mut results = Vec::new();
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for (index, shape) in Shape::ALL.into_iter().enumerate() {
            let (k, n) = shape.dims();
            let w = if xw(rows) { Surface::new(&gpu, k, n, false)? } else { Surface::new(&gpu, n, k, false)? };
            let y = || if xw(rows) { Surface::new(&gpu, rows, n, true) } else { Surface::new(&gpu, n, rows, true) };
            let y = [y()?, y()?];
            let x = Surface::new(&gpu, rows, k, false)?;
            let packed = gpu.buffer_from(&(0..n * k / 128 * 10).map(|_| next()).collect::<Vec<_>>())?;
            let dims = gpu.buffer_from(&[0u32, 0, (k / 128) as u32, (k / 128) as u32, n as u32])?;
            gpu.run(|e| {
                e.dispatch(
                    &size.pipes.decode[&320],
                    &[(&packed).into(), (&w.buf).into(), (&dims).into()],
                    [n, k / 128, 1],
                    [32, 4, 1],
                )
            })?;
            // SAFETY: this fresh surface has no other view in use and has not been submitted.
            for v in unsafe { x.buf.as_mut_slice::<u8>() } {
                *v = (next() >> 24) as u8;
            }
            // Consume the same random stream for each shape regardless of graph padding.
            for _ in rows * k..1024 * k {
                next();
            }
            job += 1;
            runner.weights.signal(job);
            runner.push(job, 0, &size.graphs[index], &x, &w, &y)?;
            assert!(runner.done.wait(job, PRODUCTS_END_MS));
            assert_eq!(runner.take().0, None);
            let t = rows.min(256);
            for half in &y {
                let bits = half.buf.to_vec::<u16>();
                results.push((0..t * n).map(|i| bits[if xw(rows) { i } else { (i % n) * rows + i / n }]).collect());
            }
            let xs = gpu.buffer_from(&vec![0.001f32; t])?;
            let scale = gpu.buffer_from(&vec![0.01f32; n])?;
            let out = gpu.buffer(t * n * 2)?;
            let acc = gpu.buffer(t * n * 4)?;
            let (a, b) = ((&y[0].buf).into(), (&y[1].buf).into());
            let (x, s, o) = ((&xs).into(), (&scale).into(), (&out).into());
            let grid = [n / 4, t / 4, 1];
            for mode in [0u32, 1, 2] {
                let d = gpu.buffer_from(&[mode, 0, n as u32, n as u32])?;
                gpu.run(|e| {
                    if mode == 0 {
                        e.dispatch(&size.pipes.store, &[a, b, x, s, o, (&d).into()], grid, [16, 16, 1])
                    } else {
                        e.dispatch(&size.pipes.add, &[a, b, x, s, o, (&d).into(), (&acc).into()], grid, [16, 16, 1])
                    }
                })?;
                if mode != 1 {
                    results.push(out.to_vec());
                }
                if mode == 0 {
                    gpu.run(|e| {
                        e.dispatch(&size.pipes.gate, &[a, b, b, a, x, s, s, o, (&d).into()], grid, [16, 16, 1])
                    })?;
                    results.push(out.to_vec());
                }
            }
        }
        Ok(results)
    };
    let reference = run(1024)?;
    for (i, actual) in run(256)?.iter().enumerate() {
        assert!(actual.iter().any(|&v| v != 0));
        let differences = actual.iter().zip(&reference[i]).filter(|(a, b)| a != b).count();
        assert_eq!(differences, 0, "rows 256, result {i}");
    }
    Ok(())
}
