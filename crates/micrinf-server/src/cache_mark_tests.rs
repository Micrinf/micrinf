//! The client's mark (`StateCache::plan_marked`): one checkpoint at the end of the marked message.
use super::*;

const B: u32 = 9_000; // message start token
const MIN: usize = 100;

fn seq(a: u32, n: u32) -> Vec<u32> {
    (a..a + n).collect()
}

fn cache(slots: usize, cap_cps: u64) -> StateCache {
    StateCache::new(slots, 10).with_checkpoints(CheckpointConfig {
        boundary: Some(B),
        boundaries: 2,
        every: 0,
        min_tokens: MIN,
        max_bytes: cap_cps * 64,
    })
}

/// [B system(30)] [B list(`list`: 20 tokens of its own)] [B question(user: 10)]; the mark is the question's start.
fn chat(system: u32, list: u32, user: u32) -> (Vec<u32>, usize) {
    let mut v = vec![B];
    v.extend(seq(100 + system * 1000, 30));
    v.push(B);
    v.extend(seq(5000 + list * 100, 20));
    let mark = v.len();
    v.push(B);
    v.extend(seq(8000 + user * 100, 10));
    (v, mark)
}

/// gen of `ids` with the planned checkpoints saved (64 bytes each)
fn run(c: &mut StateCache, ids: &[u32], mark: Option<usize>) -> (Plan, Vec<String>) {
    let plan = c.plan_marked(ids, mark);
    let saved: Vec<(String, u64)> = plan.checkpoints.iter().map(|(_, n)| (n.clone(), 64)).collect();
    c.after_gen(ids, &[7, 248046], None);
    let drops = c.checkpoints_saved(ids, &saved);
    (plan, drops)
}

#[test]
fn a_mark_below_the_minimum_gives_a_checkpoint_and_a_new_chat_reads_only_its_question() {
    let mut c = cache(4, 10);
    let (a, mark) = chat(0, 0, 0);
    assert!(mark < MIN, "the point of the test: the mark lies below min_tokens");
    let (plan, _) = run(&mut c, &a, Some(mark));
    assert_eq!(plan.checkpoints, vec![(mark, "c1".to_string())]);
    // a new chat with the same system + list and another question
    let (b, mark_b) = chat(0, 0, 1);
    let (plan, _) = run(&mut c, &b, Some(mark_b));
    assert_eq!((plan.base, plan.reused), (Base::Checkpoint("c1".into()), mark));
    assert!(plan.checkpoints.is_empty(), "the same position again makes no second copy");
    assert_eq!(c.checkpoint_names(), vec!["c1"]);
}

#[test]
fn without_a_mark_nothing_changes() {
    let (a, _) = chat(0, 0, 0);
    let mut x = cache(4, 10);
    let mut y = cache(4, 10);
    let plan = x.plan(&a);
    assert_eq!(plan, y.plan_marked(&a, None));
    assert!(plan.checkpoints.is_empty(), "below min_tokens: none");
    // a mark outside the prompt is none, too
    assert!(y.plan_marked(&a, Some(a.len())).checkpoints.is_empty());
    assert!(y.plan_marked(&a, Some(0)).checkpoints.is_empty());
}

#[test]
fn the_mark_next_to_a_rule_boundary_is_one_checkpoint() {
    let mut c = StateCache::new(4, 10).with_checkpoints(CheckpointConfig {
        boundary: Some(B),
        boundaries: 2,
        every: 0,
        min_tokens: 5,
        max_bytes: 10 * 64,
    });
    let (a, mark) = chat(0, 0, 0);
    // the rules give the starts 31 and 52; the mark is the second
    let (plan, _) = run(&mut c, &a, Some(mark));
    assert_eq!(plan.checkpoints.iter().map(|x| x.0).collect::<Vec<_>>(), vec![31, mark]);
}

#[test]
fn marked_checkpoints_are_at_most_two_and_do_not_use_up_the_memory_cap() {
    let mut c = cache(8, 4);
    // a long chat: its own checkpoints (message starts at or after MIN)
    let long = {
        let mut v = vec![B];
        v.extend(seq(100, 110));
        v.push(B);
        v.extend(seq(3000, 60));
        v.push(B);
        v.extend(seq(6000, 20));
        v
    };
    let (plan, _) = run(&mut c, &long, None);
    assert_eq!(plan.checkpoints.len(), 2);
    let own = c.checkpoint_names();
    // several document chats, each with its own list
    for list in 0..5 {
        let (d, mark) = chat(0, list, 0);
        let (_, drops) = run(&mut c, &d, Some(mark));
        let names = c.checkpoint_names();
        assert!(own.iter().all(|n| names.contains(n)), "{list}: the long chat's checkpoints stay: {names:?} {drops:?}");
        assert!(names.len() <= 4);
    }
    // two marked ones are kept besides the long chat's two (the cap of 4 holds those)
    assert_eq!(c.checkpoint_names().len(), 4);
    // and the long chat's next turn still finds its state
    let mut next = long.clone();
    next.extend([7, 8, 9]);
    let plan = c.plan(&next);
    assert!(plan.reused > 0, "{plan:?}");
}

#[test]
fn more_than_two_marked_checkpoints_drop_the_oldest_marked_even_below_the_memory_cap() {
    let mut c = cache(8, 100);
    let mut marks = vec![];
    for list in 0..3 {
        let (d, mark) = chat(0, list, 0);
        let (plan, _) = run(&mut c, &d, Some(mark));
        marks.push(plan.checkpoints[0].1.clone());
    }
    assert_eq!(c.checkpoint_names(), vec![marks[1].clone(), marks[2].clone()]);
}

#[test]
fn a_text_match_leaves_the_mark_out() {
    // the checkpoint position is a position in the tokens of the prompt as the client sent it
    let mut c = cache(4, 10);
    let (a, mark) = chat(0, 0, 0);
    let plan = c.plan_marked(&a, Some(mark));
    assert!(plan.text_ids.is_none());
    assert_eq!(plan.checkpoints.len(), 1);
}

#[test]
fn the_slots_of_marked_chats_never_push_out_the_slot_of_another_chat() {
    let mut c = cache(3, 10);
    let long: Vec<u32> = [vec![B], seq(100, 300)].concat();
    run(&mut c, &long, None);
    for list in 0..6 {
        let (d, mark) = chat(0, list, 0);
        run(&mut c, &d, Some(mark));
        // the long chat's slot is the first one saved (when the first document chat came)
        assert!(c.slot_ids().iter().any(|s| s.starts_with(&long)), "{list}: the long chat's slot stays");
        assert!(c.slot_ids().len() <= 3);
    }
    // two marked slots at most (and the long chat's)
    assert_eq!(c.slot_ids().len(), 3);
    assert!(c.slot_ids().iter().filter(|s| !s.starts_with(&long)).all(|s| s.len() < 100));
}

#[test]
fn without_marks_the_slots_are_as_before() {
    let mut c = cache(2, 10);
    let mut seen = vec![];
    for k in 0..5u32 {
        let ids: Vec<u32> = [vec![B], seq(1000 * (k + 1), 40)].concat();
        let plan = c.plan(&ids);
        c.after_gen(&ids, &[7, 248046], None);
        seen.push(plan.ops);
    }
    // plain LRU: from the fourth conversation on, the oldest slot is dropped before a new one is saved
    assert_eq!(seen[3], vec![Op::Drop("s1".into()), Op::Save("s3".into()), Op::Reset]);
    assert_eq!(seen[4], vec![Op::Drop("s2".into()), Op::Save("s4".into()), Op::Reset]);
}

#[test]
fn a_sequence_that_copied_a_marked_prefix_knows_its_chat_is_a_marked_one() {
    // (the checkpoint lives in another sequence's cache; this one only adopted it)
    let mut c = cache(2, 10);
    let long: Vec<u32> = [vec![B], seq(100, 300)].concat();
    run(&mut c, &long, None);
    assert_eq!(c.keep_live(&[]), vec![Op::Save("s1".into())]);
    let (d, mark) = chat(0, 0, 0);
    c.adopt(&d[..mark]);
    c.note_marked(&d[..mark]);
    c.after_gen(&d, &[7, 248046], None);
    // the long chat is kept as a slot before the copy; the document chat's slot is a marked one, and a third
    // conversation takes the marked slot's place, not the long chat's
    assert_eq!(c.keep_live(&[]), vec![Op::Save("s2".into())]);
    let other: Vec<u32> = [vec![B], seq(9000, 200)].concat();
    c.adopt(&other);
    c.after_gen(&other, &[7, 248046], None);
    let ops = c.keep_live(&[]);
    assert_eq!(ops, vec![Op::Drop("s2".into()), Op::Save("s3".into())]);
}

#[test]
fn the_chat_that_made_the_mark_does_not_lose_it_to_its_own_checkpoints() {
    // a cap of two checkpoints (per sequence, as in the server): the mark, then a second turn with two message starts
    // past the minimum
    let mut c = cache(4, 2);
    let (a, mark) = chat(0, 0, 0);
    run(&mut c, &a, Some(mark));
    let mut turn2 = a.clone();
    turn2.extend([7, 248046, B]);
    turn2.extend(seq(20_000, 150));
    turn2.push(B);
    turn2.extend(seq(30_000, 20));
    turn2.push(B);
    turn2.extend(seq(40_000, 10));
    let (plan, drops) = run(&mut c, &turn2, None);
    assert_eq!(plan.checkpoints.len(), 2, "{plan:?}");
    assert!(c.is_marked("c1") && c.checkpoint_names().contains(&"c1".to_string()), "{drops:?}");
    // a new chat with the same list still finds the mark
    let (b, mark_b) = chat(0, 0, 1);
    assert_eq!(c.plan_marked(&b, Some(mark_b)).reused, mark);
}
