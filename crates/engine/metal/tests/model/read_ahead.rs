//! Reading a chunk's embedding and n-gram rows ahead never changes an output, however far the reading is when the chunk
//! starts: the same logits, bit for bit, without it, after it has finished, and from the reading of a longer chunk.
use micrinf_engine_metal::engine::{Engine, EngineOpts};

#[test]
fn reading_ahead_never_changes_the_logits() {
    let Some(model) = crate::model() else { return };
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 8192;
    o.mtp = 0;
    let mut e = Engine::new(&o).unwrap();
    let ids: Vec<u32> = (0..6000u32).map(|i| 1000 + (i * 7919 + 104729) % 20000).collect();
    // one long chunk, one of a length of its own, several chunks
    for n in [2048, 1700, 5000] {
        let mut want: Option<Vec<u32>> = None;
        for (how, ahead) in [("not read ahead", 0), ("read ahead", n), ("read for a longer chunk", n + 300)] {
            e.reset();
            if ahead > 0 {
                e.prefill_soon(&[], &ids[..ahead], 0);
                std::thread::sleep(std::time::Duration::from_millis(1500));
            }
            e.prefill(&ids[..n], &mut |_, _| {}).unwrap();
            let got: Vec<u32> = e.logits().iter().map(|x| x.to_bits()).collect();
            let same = want.get_or_insert_with(|| got.clone()) == &got;
            assert!(same, "{n} tokens, {how}: other logits than without reading ahead");
            e.drop_read_ahead();
        }
    }
}
