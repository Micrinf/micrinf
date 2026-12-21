//! Image prompts as work units: the vision tower's rows are made one image per unit, so a stop, a failing image and
//! another sequence's turn are looked at between images (backend/task.rs `image_unit`). Needs a model folder with a
//! `vision/` part; skips without it.
use std::sync::Arc;

use crate::{greedy, prompt};
use micrinf_engine_common::model::IMAGE_PAD;
use micrinf_engine_common::vision::{vision_in, Grid, ImageSource, Patches};
use micrinf_engine_metal::backend::{From, GenEvent, MetalBackend, Quota, RunOut};
use micrinf_engine_metal::qwen4::run::EngineOpts;

const GRID: Grid = Grid { h: 48, w: 48 };

/// An image of random patches (`seed` makes them and the digest); `corrupt`: its patches cannot be made.
fn image(seed: u8, corrupt: bool) -> Arc<ImageSource> {
    Arc::new(ImageSource::new([seed; 32], GRID, move || {
        if corrupt {
            return Err(micrinf_engine_common::Error("corrupt image".into()));
        }
        let mut s = seed as u64 + 1;
        let data = (0..GRID.patches() * 768)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        Ok(Patches { grid: GRID, temporal: 1, data })
    }))
}

/// Text, an image, text, an image, text.
fn two_image_prompt() -> Vec<u32> {
    [prompt(10, 1), vec![IMAGE_PAD; GRID.pads()], prompt(8, 2), vec![IMAGE_PAD; GRID.pads()], prompt(8, 3)].concat()
}

/// Runs `seq` with `quota` until it is not yielding: (tokens, last result).
fn finish(b: &mut MetalBackend, seq: usize, quota: &Quota) -> (Vec<u32>, RunOut) {
    let mut out = Vec::new();
    loop {
        let r = b
            .run(seq, quota.clone(), &mut |ev| {
                if let GenEvent::Token(t) = ev {
                    out.push(t)
                }
            })
            .unwrap();
        if !matches!(r, RunOut::Yield) {
            return (out, r);
        }
    }
}

#[test]
fn the_tower_is_work_units_that_can_be_stopped_shared_and_fail() {
    let Some(model) = crate::model() else { return };
    if vision_in(&model.dir).is_none() {
        eprintln!("skipped: the model has no vision part");
        return;
    }
    let mut o = EngineOpts::new(&model.dir);
    o.capacity = 8192;
    o.seqs = 2;
    let mut b = MetalBackend::spawn(o).unwrap();
    let unit = Quota { units: 1, ..Quota::default() };
    let n = 12u32;
    let ids = two_image_prompt();
    let start = |b: &mut MetalBackend, imgs: Vec<(Arc<ImageSource>, usize)>, ids: &[u32]| {
        b.set_images(imgs);
        b.start(From::Live, ids, n, &greedy(), None, vec![])
    };

    // the references: text on a sequence that never saw an image, then the whole image prompt alone
    let text = prompt(40, 5);
    b.select(0).unwrap();
    b.release().unwrap();
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    let (want_text, _) = finish(&mut b, 0, &Quota::default());
    b.release().unwrap();
    start(&mut b, vec![(image(1, false), 0), (image(2, false), 0)], &ids).unwrap();
    let (want_img, r) = finish(&mut b, 0, &Quota::default());
    assert!(matches!(r, RunOut::Done(_)));
    // (and the text again after the images: the same)
    b.release().unwrap();
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_text, "text after an image prompt");

    // (the same stop on a text prompt: what the engine did before images)
    b.release().unwrap();
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    let r = b.run(0, Quota { cancel: true, ..unit.clone() }, &mut |_| {}).unwrap();
    assert!(matches!(&r, RunOut::Done(_)));
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_text, "text after a stopped text prompt");

    // (the same stop before the tower's first unit)
    b.release().unwrap();
    start(&mut b, vec![(image(1, false), 0), (image(2, false), 0)], &ids).unwrap();
    let r = b.run(0, Quota { cancel: true, ..unit.clone() }, &mut |_| {}).unwrap();
    assert!(matches!(&r, RunOut::Done(_)));
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_text, "text after a stop before the first image");

    // a stop between the images: the first unit makes the first image, then the flag is set
    b.release().unwrap();
    start(&mut b, vec![(image(1, false), 0), (image(2, false), 0)], &ids).unwrap();
    assert!(matches!(b.run(0, unit.clone(), &mut |_| {}).unwrap(), RunOut::Yield));
    let t = std::time::Instant::now();
    let r = b.run(0, Quota { cancel: true, ..unit.clone() }, &mut |_| {}).unwrap();
    assert!(matches!(&r, RunOut::Done(e) if e.reason == micrinf_engine_metal::backend::EndReason::Cancelled), "{r:?}");
    assert!(t.elapsed().as_secs_f64() < 1.0, "the stop was answered after {:?}", t.elapsed());
    b.release().unwrap();
    // the next requests on the same sequence: text, then the same images again (their rows are kept: no repeat)
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_text, "text after a stopped image prompt");
    b.release().unwrap();
    start(&mut b, vec![(image(1, false), 0), (image(2, false), 0)], &ids).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_img, "the images after a stop");

    // another sequence gets its turn between the two images
    for s in 0..2 {
        b.select(s).unwrap();
        b.release().unwrap();
    }
    b.select(0).unwrap();
    start(&mut b, vec![(image(3, false), 0), (image(4, false), 0)], &ids).unwrap();
    b.select(1).unwrap();
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert!(matches!(b.run(0, unit.clone(), &mut |_| {}).unwrap(), RunOut::Yield), "the first image is one unit");
    let (other, r) = finish(&mut b, 1, &Quota::default());
    assert!(matches!(r, RunOut::Done(_)));
    assert_eq!(other, want_text, "the text sequence between the two images");
    let (got, r) = finish(&mut b, 0, &unit);
    assert!(matches!(r, RunOut::Done(_)));
    assert_eq!(got.len(), n as usize);

    // a corrupt second image: an error, and the sequence works for the next request
    b.select(0).unwrap();
    b.release().unwrap();
    start(&mut b, vec![(image(5, false), 0), (image(6, true), 0)], &ids).unwrap();
    let e = loop {
        match b.run(0, unit.clone(), &mut |_| {}) {
            Ok(RunOut::Yield) => {}
            Ok(r) => panic!("no error: {r:?}"),
            Err(e) => break e,
        }
    };
    assert!(e.to_string().contains("corrupt image"), "{e}");
    b.start(From::Live, &text, n, &greedy(), None, vec![]).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_text, "text after a corrupt image");
    b.release().unwrap();
    start(&mut b, vec![(image(1, false), 0), (image(2, false), 0)], &ids).unwrap();
    assert_eq!(finish(&mut b, 0, &Quota::default()).0, want_img, "the images after an error");

    // checkpoints inside an image, right after its first pad, and two tokens after its last one: alone (one chunk up to
    // the checkpoint) and in small chunks, as beside another request
    let first = 10 + GRID.pads() / 2;
    let second = 10 + GRID.pads() + 8;
    for (at, quota) in [(first, Quota::default()), (second + 1, unit.clone()), (second + GRID.pads() + 2, unit.clone())]
    {
        let quota = Quota { prefill_rows: if quota.units == 1 { GRID.pads() / 3 } else { 0 }, ..quota };
        b.release().unwrap();
        b.set_images(vec![(image(1, false), 0), (image(2, false), 0)]);
        b.start(From::Live, &ids, n, &greedy(), None, vec![(at, "cut".into())]).unwrap();
        let (got, r) = finish(&mut b, 0, &quota);
        let RunOut::Done(end) = r else { panic!("{r:?}") };
        assert_eq!(got.len(), n as usize, "checkpoint at {at}");
        assert_eq!(end.checkpoints.len(), 1, "checkpoint at {at}");
    }
}
