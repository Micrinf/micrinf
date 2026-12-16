//! The start-up measurement of the verify passes (engine/sums.rs) leaves no trace: prompts, decode steps and tree passes
//! after it give the same logits, bit for bit, as an engine that has not measured.
use micrinf_engine_metal::engine::{Engine, EngineOpts};

#[test]
fn the_measurement_leaves_no_trace() {
    let Some(model) = crate::model() else { return };
    let run = |measure: bool| {
        let mut o = EngineOpts::new(&model.dir);
        o.capacity = 8192;
        o.mtp = 0;
        let mut e = Engine::new(&o).unwrap();
        e.enable_tree().unwrap();
        if measure {
            let ms = e.measure_sums().unwrap().expect("a measurement");
            assert!(ms.cores.iter().chain(&ms.mixed).all(|&x| x > 0.0), "{ms:?}");
            assert_eq!(e.pos, 0);
        }
        let mut out: Vec<Vec<f32>> = Vec::new();
        for n in [40, 2300u32] {
            // (the first prompt finds the engine as the measurement left it)
            if !out.is_empty() {
                e.reset();
            }
            let ids: Vec<u32> = (0..n).map(|i| 1000 + (i * 7919) % 20000).collect();
            let mut t = e.prefill(&ids, &mut |_, _| {}).unwrap().step.token;
            out.push(e.logits());
            for _ in 0..3 {
                t = e.step(t).unwrap().token;
                out.push(e.logits());
            }
            e.spec_verify_tree(&[t, 1001, 1002, 1003], &[-1, 0, 1, 0]).unwrap();
            out.extend((0..4).map(|r| e.spec_logits(r)));
            e.spec_commit_tree(&[0]).unwrap();
        }
        out
    };
    let (a, b) = (run(false), run(true));
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()), "logits {i} differ after the measurement");
    }
}
