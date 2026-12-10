//! Merged decode passes over several sequences' generations (with MTP drafts when the row budget allows).

use super::*;

/// The MTP cache set up for sequence `q` (its rows and row count), `f` run, the row count stored back.
pub(super) fn with_mtp_of<R>(e: &Engine, m: &mut Mtp, sq: &mut Seqs, q: usize, f: impl FnOnce(&mut Mtp) -> R) -> R {
    let cur = e.selected();
    let saved = (m.cache.offset, m.cache.limit, m.cache.pt.take());
    if q != cur {
        m.cache.offset = sq.mtp_off[q];
    }
    m.cache.limit = e.pool().seqs[q].0.len;
    m.cache.pt = Some(e.page_table(q).clone());
    let out = f(m);
    if q != cur {
        sq.mtp_off[q] = m.cache.offset;
        m.cache.offset = saved.0;
    }
    m.cache.limit = saved.1;
    m.cache.pt = saved.2;
    out
}

/// A sequence's bus rows of the last merged pass, as the MTP drafter's base (only `bus` is used by `update`).
pub(super) struct MergedBus<'a>(Option<mtp::BusView<'a>>);

impl mtp::SpecBase for MergedBus<'_> {
    fn is_eos(&self, _: u32) -> bool {
        false
    }
    fn chunk(&self) -> usize {
        1
    }
    fn prefill(&mut self, _: &[u32], _: bool) -> Result<Option<u32>> {
        Err(Error("merged bus: no prefill".into()))
    }
    fn verify(&mut self, _: &[u32]) -> Result<Vec<u32>> {
        Err(Error("merged bus: no verify".into()))
    }
    fn commit(&mut self, _: &[u32], _: usize) -> Result<()> {
        Err(Error("merged bus: no commit".into()))
    }
    fn bus(&self) -> Option<mtp::BusView<'_>> {
        self.0
    }
}

/// Row budget of a merged decode pass (`MICRINF_MERGED_ROWS`, 1..=MMAX): the streams' rows first; when every stream
/// of the pass can also have its MTP draft row (2 rows each within the budget), each MTP stream verifies its draft.
pub(super) fn merged_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("MICRINF_MERGED_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MERGED_ROWS)
            .clamp(1, crate::engine::MERGED_MAX_ROWS)
    })
}

/// Profile of merged passes per (streams, rows) (`MICRINF_MERGED_PROF=1`): every 64 passes a log line with the mean times (ms): select +
/// reserve, pass host prep, pass GPU, pass wall, token choice, commit, MTP head updates; and tokens per pass.
pub(super) fn merged_prof(streams: usize, rows: usize, emitted: usize, t: [f64; 9]) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("MICRINF_MERGED_PROF").is_ok_and(|v| v != "0")) {
        return;
    }
    static P: Mutex<Option<HashMap<(usize, usize), (usize, usize, [f64; 9])>>> = Mutex::new(None);
    let mut g = P.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    let x = m.entry((streams, rows)).or_insert((0, 0, [0.0; 9]));
    x.0 += 1;
    x.1 += emitted;
    for (a, b) in x.2.iter_mut().zip(t) {
        *a += b;
    }
    if x.0 == 64 {
        let n = x.0 as f64;
        let ms: Vec<String> = x.2.iter().map(|v| format!("{:.2}", 1e3 * v / n)).collect();
        eprintln!(
            "merged passes: {streams} streams {rows} rows x{}: {:.2} tokens/pass; ms select {} prep {} gpu {} pass {} \
             pick {} commit {} mtp {} (head gpu {}) inputs {}",
            x.0,
            x.1 as f64 / n,
            ms[0],
            ms[1],
            ms[2],
            ms[3],
            ms[4],
            ms[5],
            ms[6],
            ms[7],
            ms[8]
        );
        *x = (0, 0, [0.0; 9]);
    }
}

/// Default row budget of merged passes: 4 = drafts with 2 streams (2 x 2 rows: +12-17 % over 1 + 1 rows, same-server
/// A/B), none with 3 (neutral to -2 %) or 4 (8-row passes cost ~2x the 4-row pass) (v0.3 T-throughput.md).
pub(super) const DEFAULT_MERGED_ROWS: usize = 4;

/// One merged decode pass over the generations of `seqs` (see [`MetalBackend::run_merged`]). Without drafts (the
/// row budget holds only the streams), the MTP cache of each sequence gets the K/V row of its position (no draft: a
/// sequence that decodes alone again first runs one cycle without drafts, which yields its next draft). With drafts
/// (budget >= 2 rows per stream), every MTP stream verifies its next token + its draft as in its own k = 1 cycle
/// (same rows, same policy and RNG: the same tokens) and the head's update yields its next draft.
pub(super) fn merged_unit(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    seqs: &[usize],
    ev: &Sender<Ev>,
) -> Result<Vec<RunOut>> {
    let t_unit = Instant::now();
    let n = seqs.len();
    let mut out: Vec<Option<RunOut>> = vec![None; n];
    let mut slots = Vec::new();
    let mut gi = Vec::new();
    for (g, &q) in seqs.iter().enumerate() {
        let t =
            sq.tasks.get(q).and_then(|t| t.as_ref()).ok_or_else(|| Error(format!("no generation on sequence {q}")))?;
        let Phase::Decode { .. } = t.phase else {
            return Err(Error(format!("sequence {q} is not decoding")));
        };
        if t.mask.is_some() {
            return Err(Error(format!("sequence {q}: a constrained generation cannot join a merged pass")));
        }
        select(e, m, sq, q)?;
        let need = e.pos + UNIT_MARGIN;
        if !reserve(e, m, need)? {
            out[g] = Some(RunOut::Blocked { need });
            continue;
        }
        slots.push(q);
        gi.push(g);
    }
    if slots.is_empty() {
        return Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect());
    }
    let t_sel = t_unit.elapsed().as_secs_f64();
    // drafts when every stream of the pass fits 2 rows
    let drafts = m.is_some() && 2 * slots.len() <= merged_budget();
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
    for &q in &slots {
        let t = sq.tasks[q].as_ref().unwrap();
        let Phase::Decode { cur, dlast } = t.phase else { unreachable!() };
        // (as the k = 1 cycle: the draft row even when one token is left, so the RNG draws are the cycle's)
        let mut v = vec![cur];
        if drafts && t.mtp {
            v.extend(dlast);
        }
        ids.push(v);
    }
    let tm = Instant::now();
    let refs: Vec<&[u32]> = ids.iter().map(|x| &x[..]).collect();
    let greedy = e.multi_verify(&slots, &refs)?;
    let t_pass = tm.elapsed().as_secs_f64();
    let eos = [e.cfg.eos as u32, 248046];
    // the sampling distributions of the sampled streams' rows, computed in parallel (pure functions of the row's
    // logits: the same as the sequential path)
    type Dist = (Vec<(f32, usize)>, Vec<f64>);
    let dists: Vec<Vec<Option<Dist>>> = {
        let er: &Engine = e;
        let jobs: Vec<(usize, usize, &[u16], &Sampling)> = slots
            .iter()
            .enumerate()
            .flat_map(|(j, &q)| {
                let t = sq.tasks[q].as_ref().unwrap();
                let sampled = t.s.temperature > 0.0;
                let (r0, n) = er.multi_rows(q).unwrap();
                (0..if sampled { n } else { 0 }).map(move |i| (j, i, er.multi_logits_f16(r0 + i), &t.s))
            })
            .collect();
        let mut out: Vec<Vec<Option<Dist>>> = ids.iter().map(|x| vec![None; x.len()]).collect();
        let res: Vec<(usize, usize, Dist)> = std::thread::scope(|sc| {
            let hs: Vec<_> = jobs
                .iter()
                .map(|&(j, i, l, s)| {
                    sc.spawn(move || {
                        let f: Vec<f32> = l.iter().map(|&h| crate::npy::f16_to_f32(h)).collect();
                        (j, i, dist(&f, s))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("sampling thread")).collect()
        });
        for (j, i, d) in res {
            out[j][i] = Some(d);
        }
        out
    };
    // emitted tokens per sequence: the k = 1 cycle's policy over its rows (greedy, or sampled from each row's logits
    // with its penalties and its RNG, as its own verify rows)
    let mut ems: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
    for (j, &q) in slots.iter().enumerate() {
        let t = sq.tasks[q].as_mut().unwrap();
        let left = t.max_new as usize - t.end.n_gen;
        let x = &ids[j];
        let g = &greedy[j];
        let rev: &[i32] = m.as_ref().map_or(&[], |m| &m.rev);
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy: t.s.temperature <= 0.0 };
        let mut em = Vec::with_capacity(x.len());
        let mut accepted = 0;
        for (i, &gt) in g.iter().enumerate() {
            let draft = x.get(i + 1).copied();
            let pick = match &dists[j][i] {
                Some((cand, p)) => pol.row_dist(cand, p, draft, |k| e.vocab_map[k] as u32),
                None => {
                    if draft == Some(gt) {
                        None
                    } else {
                        Some(gt)
                    }
                }
            };
            let (tok, stop) = match pick {
                None => {
                    accepted += 1;
                    (draft.unwrap(), false)
                }
                Some(y) => (y, true),
            };
            em.push(tok);
            if stop || eos.contains(&tok) || em.len() >= left {
                break;
            }
        }
        if x.len() > 1 {
            t.st.cycles += 1;
            t.st.drafted += x.len() - 1;
            t.st.accepted += accepted;
            if t.st.accept_hist.len() < x.len() {
                t.st.accept_hist.resize(x.len(), 0);
            }
            t.st.accept_hist[accepted] += 1;
        }
        ems.push(em);
    }
    let t_pick = tm.elapsed().as_secs_f64();
    let keeps: Vec<usize> = ems.iter().map(|x| x.len()).collect();
    e.multi_commit(&slots, &keeps)?;
    let t_commit = tm.elapsed().as_secs_f64();
    // MTP rows of the consumed positions (K/V; with drafts the head also yields each stream's next draft): one head
    // pass for all streams (rows of every stream, as its own step), else one step per stream
    let mut next: Vec<Option<u32>> = vec![None; slots.len()];
    let mut head_gpu = 0.0;
    let mtp_rows: usize =
        slots.iter().zip(&ems).filter(|(q, _)| sq.tasks[**q].as_ref().unwrap().mtp).map(|(_, x)| x.len()).sum();
    let batched = mtp_rows > 0 && mtp_rows <= mtp::head::MAXR;
    if let (Some(mt), true) = (m.as_mut(), batched) {
        let cur = e.selected();
        let pool = e.pool();
        let mut gq = Vec::new();
        let mut groups = Vec::new();
        for (j, &q) in slots.iter().enumerate() {
            let t = sq.tasks[q].as_ref().unwrap();
            if !t.mtp {
                continue;
            }
            let em = &ems[j];
            let last = *em.last().unwrap();
            let left = t.max_new as usize - t.end.n_gen - em.len();
            let (r0, _) = e.multi_rows(q).unwrap();
            let bus = e.multi_bus(r0, em.len()).unwrap();
            let reg = pool.seqs[q].0;
            let offset = if q == cur { mt.cache.offset } else { sq.mtp_off[q] };
            groups.push(mtp::HeadGroup {
                bus: (bus.buf, bus.offset),
                pt: e.page_table(q),
                offset,
                limit: reg.len,
                ids: em,
                draft: drafts && !eos.contains(&last) && left > 0,
            });
            gq.push(j);
        }
        let Mtp { gpu, head, cache, shared, emb, .. } = mt;
        let memb = e.multi_embeddings(emb);
        let (d, hg) = head.step_multi(gpu, &shared.lm_head(), &memb, cache, &groups)?;
        head_gpu = hg;
        for (i, &j) in gq.iter().enumerate() {
            let q = slots[j];
            next[j] = d[i];
            let off = groups[i].offset + ems[j].len();
            if q == cur {
                mt.cache.offset = off;
            } else {
                sq.mtp_off[q] = off;
            }
        }
        sq.last_mtp = None;
    } else if let Some(mt) = m.as_mut() {
        for (j, &q) in slots.iter().enumerate() {
            let t = sq.tasks[q].as_ref().unwrap();
            if !t.mtp {
                continue;
            }
            let em = &ems[j];
            let last = *em.last().unwrap();
            let left = t.max_new as usize - t.end.n_gen - em.len();
            let want = drafts && !eos.contains(&last) && left > 0;
            let (r0, _) = e.multi_rows(q).unwrap();
            let bus = MergedBus(e.multi_bus(r0, em.len()));
            next[j] = with_mtp_of(e, mt, sq, q, |mt| -> Result<Option<u32>> {
                let Mtp { gpu, head, cache, shared, emb, .. } = mt;
                let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
                mtp::Drafter::update(&mut dr, &bus, em, want)
            })?;
        }
        sq.last_mtp = None;
    }
    let dt = tm.elapsed().as_secs_f64();
    let rows: usize = ids.iter().map(|x| x.len()).sum();
    let emitted: usize = ems.iter().map(|x| x.len()).sum();
    merged_prof(
        slots.len(),
        rows,
        emitted,
        [
            t_sel,
            e.multi_host_s(),
            e.multi_gpu_s(),
            t_pass,
            t_pick - t_pass,
            t_commit - t_pick,
            dt - t_commit,
            head_gpu,
            e.multi_host_in_s(),
        ],
    );
    for (j, &q) in slots.iter().enumerate() {
        let mut looped = false;
        for &tok in &ems[j] {
            e.penalty_add_slot(q, tok);
            looped = looped || (!eos.contains(&tok) && e.looped_slot(q).is_some());
            let _ = ev.send(Ev::Seq(q, GenEvent::Token(tok)));
        }
        let t = sq.tasks[q].as_mut().unwrap();
        let tok = *ems[j].last().unwrap();
        t.end.n_gen += ems[j].len();
        t.phase = Phase::Decode { cur: tok, dlast: next[j] };
        t.prof.1 += 1;
        t.prof.3 += dt;
        let done = looped || eos.contains(&tok) || t.end.n_gen >= t.max_new as usize;
        if looped && !eos.contains(&tok) {
            t.end.reason = EndReason::Loop;
        }
        let g = gi[j];
        out[g] = Some(if done {
            let mut t = sq.tasks[q].take().unwrap();
            select(e, m, sq, q)?;
            let end = finish(e, &mut t);
            RunOut::Done(end)
        } else {
            RunOut::Yield
        });
    }
    Ok(out.into_iter().map(|o| o.unwrap_or(RunOut::Yield)).collect())
}
