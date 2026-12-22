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
