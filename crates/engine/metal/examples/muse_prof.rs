//! `muse_prof <model folder> <ctx tokens> <rows> [reps]`: GPU time per kernel stage of one verify pass (`rows` rows at a cache of
//! `ctx` tokens) and of one draft pass (`rows - 1` drafts), by running each stage's kernels alone (all layers) through `Model::profile` /
//! `Draft::profile`. The context is the id file's tokens (`MUSE_IDS`, a comma separated list, repeated) or a counting pattern.
//! The rest of the pass (the whole minus the sum of the stages) is the gaps between kernels and the overlap.
#[cfg(target_os = "macos")]
fn main() {
    use micrinf_engine_metal::muse::{draft::Draft, model::Want, Model};
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let ctx: usize = a[2].parse().unwrap();
    let rows: usize = a[3].parse().unwrap();
    let reps: usize = a.get(4).map_or(5, |v| v.parse().unwrap());
    let t_load = std::time::Instant::now();
    let mut model = Model::load(dir).unwrap();
    let mut draft = Draft::load(&dir.join("dflash2"), &model).unwrap();
    model.enable_capture(&draft.cfg.target_layers).unwrap();
    eprintln!("loaded model and draft in {:.1} s", t_load.elapsed().as_secs_f64());
    let base: Vec<u32> = match std::env::var("MUSE_IDS") {
        Ok(s) => s.split(',').map(|x| x.parse().unwrap()).collect(),
        Err(_) => (0..997u32).map(|i| 1000 + (i * 7919) % 50000).collect(),
    };
    let ids: Vec<u32> = (0..ctx).map(|i| base[i % base.len()]).collect();
    let mut kv = model.new_kv(ctx + 4096).unwrap();
    model.forward(&mut kv, &ids, Want::Nothing, None).unwrap();
    let block: Vec<u32> = (0..rows).map(|i| base[(ctx + i) % base.len()]).collect();
    // the draft needs context rows to read: the captured rows of the last pass
    let anchor = block[0];
    model.forward(&mut kv, &block, Want::Rows(rows), None).unwrap();
    if let Ok(path) = std::env::var("MUSE_LOGITS") {
        // the logits of the verify pass (f32, rows x vocab), to compare two kernels' outputs
        let bytes: Vec<u8> = (0..rows).flat_map(|i| model.logits_vec(i)).flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
        kv.len = ctx + rows;
    }
    let feats = model.features().unwrap().clone();
    draft.push_context(&mut model, &feats, rows, ctx).unwrap();
    let _ = &feats;
    let mut sums: Vec<(&str, f64)> = vec![];
    let (mut whole, mut n) = (0.0, 0);
    let mut wall = 0.0;
    for r in 0..=reps {
        kv.len = ctx;
        let t0 = std::time::Instant::now();
        let (st, w) = model.profile(&mut kv, &block, Want::Rows(rows)).unwrap();
        wall += t0.elapsed().as_secs_f64();
        if r == 0 {
            continue;
        }
        if sums.is_empty() {
            sums = st.iter().map(|&(k, _)| (k, 0.0)).collect();
        }
        for (i, (_, v)) in st.iter().enumerate() {
            sums[i].1 += v;
        }
        whole += w;
        n += 1;
    }
    let _ = wall;
    println!("VERIFY {rows} rows at {ctx} keys (ms per pass, mean of {n}): whole pass {:.1}", 1e3 * whole / n as f64);
    let total: f64 = sums.iter().map(|x| x.1).sum::<f64>() / n as f64;
    for (k, v) in &sums {
        println!("  {k:14} {:7.2}", 1e3 * v / n as f64);
    }
    println!("  {:14} {:7.2}  (stages alone) | rest {:.1}", "sum", 1e3 * total, 1e3 * (whole / n as f64 - total));
    let (mut dsums, mut dwhole, mut dwall) = (Vec::<(&str, f64)>::new(), 0.0, 0.0);
    let drafts = rows - 1;
    let mut m = 0;
    for r in 0..=reps {
        let (st, w, wl) = draft.profile(&mut model, anchor, ctx + rows, drafts).unwrap();
        if r == 0 {
            continue;
        }
        if dsums.is_empty() {
            dsums = st.iter().map(|&(k, _)| (k, 0.0)).collect();
        }
        for (i, (_, v)) in st.iter().enumerate() {
            dsums[i].1 += v;
        }
        dwhole += w;
        dwall += wl;
        m += 1;
    }
    println!("DRAFT {drafts} drafts at {ctx} keys (ms per pass, mean of {m}): whole {:.1} (wall {:.1}, so the CPU walk is {:.1})", 1e3 * dwhole / m as f64, 1e3 * dwall / m as f64, 1e3 * (dwall - dwhole) / m as f64);
    for (k, v) in &dsums {
        println!("  {k:14} {:7.2}", 1e3 * v / m as f64);
    }
    // the context update after a cycle: rows rows through fc and the K / V of the 5 layers
    let t = (0..=reps)
        .map(|_| {
            let g = draft.gpu_s;
            let _ = g;
            let t0 = std::time::Instant::now();
            draft.push_context(&mut model, &feats, rows, ctx).unwrap();
            t0.elapsed().as_secs_f64()
        })
        .skip(1)
        .sum::<f64>();
    println!("CONTEXT update of {rows} rows: wall {:.1} ms", 1e3 * t / reps as f64);
}

#[cfg(not(target_os = "macos"))]
fn main() {}
