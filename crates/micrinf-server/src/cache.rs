//! Prefix / state reuse across stateless API requests.
//!
//! Claude Code resends the whole conversation every request, interleaved with auxiliary requests that have a
//! different system prompt. The runner keeps
//!   live : prompt + generated[..-1] of the last gen (the last generated id, normally EOS, is never fed back),
//!   snap : the last gen's prompt (state right after prefill),
//!   slots: named copies of live (`save`), restorable with `load`,
//!   checkpoints: light copies (recurrent state only: DeltaNet + conv states, no KV rows) taken during a prefill at
//!         message boundaries (end of the tools block, end of the next block) and every `every` tokens; restorable
//!         while the KV rows of their token prefix still exist: in the KV buffers (`kv`, the tokens the rows hold),
//!         in a slot, or in snap. Several conversations that share a system prompt + tools (new Claude Code sessions)
//!         then prefill only what follows it.
//! For each request we pick the candidate whose token list is the LONGEST proper prefix of the new prompt
//! (the remainder must contain at least one id: a recurrent state cannot be rewound), restore it, and send only
//! the remainder. Before switching away from a long conversation (best candidate is not live / snap), live is saved
//! into an LRU slot so the conversation can be resumed after the auxiliary request.
//! This generalizes the reference chat session's plan (live, then snap, else reset) to slots and checkpoints.
//!
//! Text match (`with_text`): a sampled reply is often not the canonical tokenization of its text, so when a client
//! sends it back as text, the prompt's tokens differ from live's although the text is the same. A cached state whose
//! bytes are a proper prefix of the prompt's bytes (added tokens such as `<|im_end|>` only matching themselves) and
//! that is longer than the best token prefix is used instead: the prompt becomes its tokens + the rest of the prompt
//! tokenized on its own, so the model sees exactly the tokens it generated. As above the whole state must match.
use std::sync::Arc;

use crate::scheduler::backend::{From, KvSource};
use crate::text::tokenizer::Tok;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Save(String),
    /// drop a slot or a checkpoint
    Drop(String),
    Load(String),
    /// restore checkpoint `name` over the KV rows of the source
    LoadCheckpoint(String, KvSource),
    Reset,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Base {
    Live,
    Snap,
    Slot(String),
    Checkpoint(String),
    Reset,
}

impl std::fmt::Display for Base {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Base::Live => f.write_str("live"),
            Base::Snap => f.write_str("snap"),
            Base::Slot(n) => write!(f, "slot:{n}"),
            Base::Checkpoint(n) => write!(f, "checkpoint:{n}"),
            Base::Reset => f.write_str("reset"),
        }
    }
}

/// Why a request reused less than some cached state shares with it (for the log).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Miss {
    /// longest common token prefix with any cached state
    pub lcp: usize,
    /// that state, e.g. "slot:s2 (25769 tokens)"
    pub with: String,
    /// what differs at token `lcp` (decoded, when the cache has a decoder)
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// runner commands to issue before `gen`, in order
    pub ops: Vec<Op>,
    pub base: Base,
    pub from: From,
    /// number of prompt ids already in the restored state; send ids[reused..]
    pub reused: usize,
    /// checkpoints to save during this gen: (offset in the remainder ids[reused..], name)
    pub checkpoints: Vec<(usize, String)>,
    /// set when a cached state shares more of the prompt's tokens than were reused
    pub miss: Option<Miss>,
    /// text match: the prompt as the restored state's tokens + the rest of its text; serve these ids instead
    pub text_ids: Option<Vec<u32>>,
}

impl Plan {
    /// A plan without checkpoints or diagnostics.
    pub fn simple(ops: Vec<Op>, base: Base, from: From, reused: usize) -> Plan {
        Plan { ops, base, from, reused, checkpoints: vec![], miss: None, text_ids: None }
    }
}

/// Where checkpoints are taken and how much memory they may hold.
#[derive(Debug, Clone)]
pub struct CheckpointConfig {
    /// the token that starts a message (`<|im_start|>`); None: no message-boundary checkpoints
    pub boundary: Option<u32>,
    /// checkpoints at the starts of messages 1..=`boundaries` (message 0 is the template's system block with the
    /// effort line and the tools; message 1 is usually the client's system prompt)
    pub boundaries: usize,
    /// also every this many tokens (0 = off)
    pub every: usize,
    /// no checkpoints before this position
    pub min_tokens: usize,
    /// host memory the checkpoints may hold (LRU beyond)
    pub max_bytes: u64,
}

/// Turns token ids into text for the miss diagnostics.
#[derive(Clone)]
pub struct Decoder(pub Arc<dyn Fn(&[u32]) -> String + Send + Sync>);

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Decoder")
    }
}

/// What the text match needs (`StateCache::with_text`): the bytes of every token (byte-level BPE: a token can hold
/// part of a UTF-8 character), the added tokens (matched only as themselves), the token of each single byte and
/// the tokenizer.
#[derive(Clone)]
pub struct TextMatch {
    tok: Arc<Tok>,
    bytes: Arc<Vec<Vec<u8>>>,
    special: Vec<u32>,
    byte_ids: Vec<Option<u32>>,
}

impl std::fmt::Debug for TextMatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TextMatch")
    }
}

impl TextMatch {
    pub fn new(tok: Arc<Tok>) -> Self {
        let bytes = tok.token_bytes().0;
        let mut special = tok.added_ids();
        special.sort_unstable();
        let mut byte_ids = vec![None; 256];
        for (id, b) in bytes.iter().enumerate() {
            if b.len() == 1 && byte_ids[b[0] as usize].is_none() && special.binary_search(&(id as u32)).is_err() {
                byte_ids[b[0] as usize] = Some(id as u32);
            }
        }
        Self { tok, bytes, special, byte_ids }
    }

    fn special(&self, t: u32) -> bool {
        self.special.binary_search(&t).is_ok()
    }

    /// The prompt's bytes and the byte offset of each of its tokens (+ the end).
    fn layout(&self, ids: &[u32]) -> (Vec<u8>, Vec<usize>) {
        let (mut p, mut off) = (Vec::new(), vec![0]);
        for &t in ids {
            p.extend_from_slice(self.bytes.get(t as usize).map(Vec::as_slice).unwrap_or_default());
            off.push(p.len());
        }
        (p, off)
    }

    /// The prompt byte where the cached tokens `c` end, if their bytes are a proper prefix of the prompt's bytes `p`
    /// (tokens `ids` at offsets `off`) and an added token in either is the same added token at the same place in the
    /// other.
    fn prefix(&self, c: &[u32], ids: &[u32], p: &[u8], off: &[usize]) -> Option<usize> {
        let k0 = lcp(c, ids);
        let (mut pos, mut j) = (off[k0], k0);
        for &t in &c[k0..] {
            let b = self.bytes.get(t as usize)?;
            // j: the prompt token that holds byte `pos`
            while j < ids.len() && off[j + 1] <= pos {
                j += 1;
            }
            let end = pos + b.len();
            if self.special(t) {
                if j >= ids.len() || off[j] != pos || ids[j] != t {
                    return None;
                }
            } else if p.get(pos..end)? != b.as_slice()
                || (j..ids.len()).take_while(|&k| off[k] < end).any(|k| self.special(ids[k]))
            {
                return None;
            }
            pos = end;
        }
        (pos < p.len()).then_some(pos)
    }

    /// Tokens for the prompt bytes from `pos` on: the bytes of a UTF-8 character split at `pos` one token each, then
    /// the text tokenized.
    fn rest(&self, p: &[u8], pos: usize) -> Option<Vec<u32>> {
        let cut = (pos..p.len()).find(|&i| p[i] & 0xC0 != 0x80).unwrap_or(p.len());
        let mut out: Vec<u32> = p[pos..cut].iter().map(|&b| self.byte_ids[b as usize]).collect::<Option<_>>()?;
        out.extend(self.tok.encode(std::str::from_utf8(&p[cut..]).ok()?).ok()?);
        Some(out)
    }
}

#[derive(Debug, Clone)]
struct Slot {
    name: String,
    ids: Vec<u32>,
    /// the chat continues a marked checkpoint: cheap to rebuild from it, so it may not push out another chat's slot
    marked: bool,
}

#[derive(Debug, Clone)]
struct Checkpoint {
    name: String,
    ids: Vec<u32>,
    bytes: u64,
    /// taken at the end of a message the client marked (`cache_control`), not by the server's own rules
    marked: bool,
}

/// Marked checkpoints (and slots that continue a mark) kept at most, per sequence. Marked checkpoints are outside the
/// memory cap and marked slots go before the others, so a client's mark never pushes out the state of another chat.
pub const MAX_MARKED: usize = 2;

#[derive(Debug, Clone, Copy)]
struct SlotMemory {
    per_token: u64,
    ring_per_token: u64,
    ring_max_tokens: usize,
    max: u64,
}

impl SlotMemory {
    fn bytes(self, tokens: usize) -> u64 {
        let global = self.per_token.saturating_mul(tokens as u64);
        let rings = self.ring_per_token.saturating_mul(tokens.min(self.ring_max_tokens) as u64);
        global.saturating_add(rings)
    }
}

#[derive(Debug, Clone)]
pub struct StateCache {
    /// tokens live represents; None = unknown (forces a reset)
    live: Option<Vec<u32>>,
    snap: Option<Vec<u32>>,
    /// LRU order: least recently used first
    slots: Vec<Slot>,
    max_slots: usize,
    /// only save live into a slot if it holds at least this many tokens
    save_min_tokens: usize,
    counter: u64,
    /// tokens whose KV rows the backend's KV buffers hold at [0, len) (rows past it are stale)
    kv: Vec<u32>,
    /// LRU order: least recently used first
    checkpoints: Vec<Checkpoint>,
    cp: Option<CheckpointConfig>,
    cp_counter: u64,
    /// checkpoints requested by the last plan: (absolute position, name)
    pending: Vec<(usize, String)>,
    /// the name in `pending` that is the client's mark
    pending_mark: Option<String>,
    /// the prefixes of the client's marks this sequence has seen (its own checkpoints, or one copied from another
    /// sequence), the last few: a conversation that continues one is cheap to rebuild
    marked_prefixes: Vec<Vec<u32>>,
    decoder: Option<Decoder>,
    /// quote the prompt text around a divergence in the miss diagnostics (else positions and roles only)
    log_prompts: bool,
    text: Option<TextMatch>,
    /// KV capacity in tokens (a text match must leave room for a generated token)
    capacity: usize,
    /// prefix of the slot / checkpoint names (one cache per backend sequence: names stay unique)
    prefix: String,
    /// the backend's snap holds its KV rows (a host copy); false: recurrent state only, its rows are the KV buffers'
    snap_rows: bool,
    /// bytes a token and optional sliding rings of a slot hold, and the memory the slots may take together
    /// (a family whose slots are large: Muse Glimmer's are full copies of the cache); None: the count of slots is the limit
    slot_memory: Option<SlotMemory>,
}

fn is_proper_prefix(pre: &[u32], ids: &[u32]) -> bool {
    pre.len() < ids.len() && ids[..pre.len()] == *pre
}

fn starts_with(ids: &[u32], pre: &[u32]) -> bool {
    ids.len() >= pre.len() && ids[..pre.len()] == *pre
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `kv` after rows [at, at + new.len()) were written with the tokens `new` (rows below `at` unchanged): the rows past
/// them stay valid only if they continue the same tokens.
fn kv_write(kv: &[u32], at: usize, new: &[u32]) -> Vec<u32> {
    let mut out = kv[..at.min(kv.len())].to_vec();
    out.extend_from_slice(new);
    let end = at + new.len();
    if kv.len() > end && kv[at..end] == *new {
        out.extend_from_slice(&kv[end..]);
    }
    out
}

impl StateCache {
    pub fn new(max_slots: usize, save_min_tokens: usize) -> Self {
        Self {
            live: Some(vec![]),
            snap: None,
            slots: vec![],
            max_slots,
            save_min_tokens,
            counter: 0,
            kv: vec![],
            checkpoints: vec![],
            cp: None,
            cp_counter: 0,
            pending: vec![],
            pending_mark: None,
            marked_prefixes: vec![],
            decoder: None,
            log_prompts: false,
            text: None,
            capacity: usize::MAX,
            prefix: String::new(),
            snap_rows: true,
            slot_memory: None,
        }
    }

    /// Limits the memory of all slots together: a slot of `n` tokens takes `n * per_token` bytes, and the oldest go
    /// first when a new one would not fit (one that alone is more than `max` is not kept).
    pub fn with_slot_memory(mut self, per_token: u64, max: u64) -> Self {
        self.slot_memory = Some(SlotMemory { per_token, ring_per_token: 0, ring_max_tokens: 0, max });
        self
    }

    /// Adds per-slot sliding-window ring bytes (capped at `max_tokens`) to [`StateCache::with_slot_memory`].
    pub fn with_slot_rings(mut self, per_token: u64, max_tokens: usize) -> Self {
        if let Some(m) = self.slot_memory.as_mut() {
            m.ring_per_token = per_token;
            m.ring_max_tokens = max_tokens;
        }
        self
    }

    /// The cache of backend sequence `i` of `n`: this one's settings with nothing cached, names prefixed with the
    /// sequence, the slots and the checkpoint memory divided between the sequences.
    pub fn for_sequence(&self, i: usize, n: usize) -> StateCache {
        // slots divided between the sequences (at least one each when there are any)
        let slots = if n > 1 && self.max_slots > 0 { self.max_slots.div_ceil(n) } else { self.max_slots };
        let mut c = StateCache::new(slots, self.save_min_tokens);
        c.cp = self.cp.clone().map(|mut cfg| {
            cfg.max_bytes /= n.max(1) as u64;
            cfg
        });
        c.decoder = self.decoder.clone();
        c.log_prompts = self.log_prompts;
        c.text = self.text.clone();
        c.capacity = self.capacity;
        c.prefix = if n > 1 { format!("q{i}.") } else { String::new() };
        // with several sequences the backend keeps light snaps (micrinf-engine backend.rs `take_snap`)
        c.snap_rows = n == 1;
        c.slot_memory = self.slot_memory.map(|m| SlotMemory { max: m.max / n.max(1) as u64, ..m });
        c
    }

    /// Prompt tokens a plan for `ids` would reuse (exact token match; no bookkeeping changes).
    pub fn reusable(&self, ids: &[u32]) -> usize {
        let mut best = 0;
        if let Some(l) = self.live.as_ref().filter(|l| !l.is_empty() && is_proper_prefix(l, ids)) {
            best = l.len();
        }
        if let Some(s) = self.snap.as_ref().filter(|s| !s.is_empty() && is_proper_prefix(s, ids) && self.snap_usable(s))
        {
            best = best.max(s.len());
        }
        for slot in &self.slots {
            if is_proper_prefix(&slot.ids, ids) {
                best = best.max(slot.ids.len());
            }
        }
        for cp in &self.checkpoints {
            if cp.ids.len() > best && is_proper_prefix(&cp.ids, ids) && self.kv_source(&cp.ids, None).is_some() {
                best = cp.ids.len();
            }
        }
        // a text match (a non-canonical reply sent back as text) counts too
        if let Some((n, ..)) = self.text_best(ids, best) {
            best = best.max(n);
        }
        best
    }

    /// The longest checkpoint whose tokens are a proper prefix of `ids` and whose KV rows this cache's backend
    /// sequence still holds (another sequence can copy them: `KvSource::Seq`): (name, its tokens).
    pub fn shared_checkpoint(&self, ids: &[u32]) -> Option<(String, Vec<u32>)> {
        self.checkpoints
            .iter()
            .filter(|c| is_proper_prefix(&c.ids, ids) && starts_with(&self.kv, &c.ids))
            .max_by_key(|c| c.ids.len())
            .map(|c| (c.name.clone(), c.ids.clone()))
    }

    /// A checkpoint the running generation of prompt `ids` just saved (its prefill is still running): recorded now,
    /// so another sequence can start from it. `checkpoints_saved` at the end does not add it twice.
    pub fn checkpoint_saved_now(&mut self, ids: &[u32], name: &str, bytes: u64) {
        let Some(&(at, _)) = self.pending.iter().find(|p| p.1 == name) else { return };
        if at < ids.len() && self.cp.is_some() && !self.checkpoints.iter().any(|c| c.name == name) {
            let marked = self.pending_mark.as_deref() == Some(name);
            if marked {
                self.note_marked(&ids[..at]);
            }
            self.checkpoints.push(Checkpoint { name: name.to_string(), ids: ids[..at].to_vec(), bytes, marked });
        }
    }

    /// The longest checkpoint that is a proper prefix of `ids` and satisfies `ok` (no KV-row check: the caller knows
    /// which rows the sequence holds).
    pub fn checkpoint_where(&self, ids: &[u32], ok: impl Fn(&[u32]) -> bool) -> Option<(String, Vec<u32>)> {
        self.checkpoints
            .iter()
            .filter(|c| is_proper_prefix(&c.ids, ids) && ok(&c.ids))
            .max_by_key(|c| c.ids.len())
            .map(|c| (c.name.clone(), c.ids.clone()))
    }

    /// The backend sequence now holds `ids` (state and KV rows), e.g. a checkpoint restored over rows copied from
    /// another sequence; snap is gone.
    pub fn adopt(&mut self, ids: &[u32]) {
        self.live = Some(ids.to_vec());
        self.kv = ids.to_vec();
        self.snap = None;
    }

    /// Tokens the live state holds (0 when unknown).
    pub fn live_len(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.len())
    }

    /// The backend's KV capacity: a text match whose prompt leaves no room for a generated token is not used (the
    /// exact-token plan serves the request instead).
    pub fn with_capacity(mut self, tokens: usize) -> Self {
        self.capacity = tokens;
        self
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Enables the text match (see the module doc).
    pub fn with_text(mut self, t: TextMatch) -> Self {
        self.text = Some(t);
        self
    }

    /// Enables checkpoints (the backend must support them).
    pub fn with_checkpoints(mut self, cfg: CheckpointConfig) -> Self {
        self.cp = (cfg.max_bytes > 0).then_some(cfg);
        self
    }

    /// Decodes tokens in the miss diagnostics: the message role and the reasoning effort, and with `log_prompts` the
    /// prompt text around the divergence (it may hold private data, so it is off unless asked for).
    pub fn with_decoder(mut self, d: Decoder, log_prompts: bool) -> Self {
        self.decoder = Some(d);
        self.log_prompts = log_prompts;
        self
    }

    pub fn live(&self) -> Option<&[u32]> {
        self.live.as_deref()
    }

    #[cfg(test)]
    pub fn slot_ids(&self) -> Vec<Vec<u32>> {
        self.slots.iter().map(|s| s.ids.clone()).collect()
    }

    pub fn slot_names(&self) -> Vec<String> {
        self.slots.iter().map(|s| s.name.clone()).collect()
    }

    pub fn checkpoint_names(&self) -> Vec<String> {
        self.checkpoints.iter().map(|c| c.name.clone()).collect()
    }

    /// Host bytes the checkpoints hold.
    pub fn checkpoint_bytes(&self) -> u64 {
        self.checkpoints.iter().map(|c| c.bytes).sum()
    }

    /// The backend cannot take checkpoints: stop asking.
    pub fn disable_checkpoints(&mut self) {
        self.cp = None;
        self.pending.clear();
    }

    /// Where the KV rows of a checkpoint with tokens `ids` can come from now.
    fn kv_source(&self, ids: &[u32], skip_slot: Option<&str>) -> Option<KvSource> {
        if starts_with(&self.kv, ids) {
            return Some(KvSource::Live);
        }
        if let Some(s) =
            self.slots.iter().rev().find(|s| Some(s.name.as_str()) != skip_slot && starts_with(&s.ids, ids))
        {
            return Some(KvSource::Slot(s.name.clone()));
        }
        if self.snap_rows && self.snap.as_deref().map(|s| starts_with(s, ids)).unwrap_or(false) {
            return Some(KvSource::Snap);
        }
        None
    }

    /// Snap is usable: it holds its KV rows, or (a light snap) the KV buffers still hold them.
    fn snap_usable(&self, s: &[u32]) -> bool {
        self.snap_rows || starts_with(&self.kv, s)
    }

    /// Decide how to serve `ids` and update the bookkeeping as if all ops succeed (on failure call `lost_all`
    /// or `invalidate`).
    pub fn plan(&mut self, ids: &[u32]) -> Plan {
        self.plan_marked(ids, None)
    }

    /// [`plan`](Self::plan) with the client's mark: `mark` is a position in `ids` (the start of a message, the end of
    /// the one the client marked) that gets a checkpoint whatever `min_tokens` says. Not used when the text match
    /// rewrites the prompt (the position would be in other tokens).
    pub fn plan_marked(&mut self, ids: &[u32], mark: Option<usize>) -> Plan {
        let mut best: (usize, Base) = (0, Base::Reset);
        if let Some(l) = &self.live {
            if !l.is_empty() && is_proper_prefix(l, ids) {
                best = (l.len(), Base::Live);
            }
        }
        if let Some(s) = &self.snap {
            if !s.is_empty() && s.len() > best.0 && is_proper_prefix(s, ids) && self.snap_usable(s) {
                best = (s.len(), Base::Snap);
            }
        }
        for slot in self.slots.iter().rev() {
            if slot.ids.len() > best.0 && is_proper_prefix(&slot.ids, ids) {
                best = (slot.ids.len(), Base::Slot(slot.name.clone()));
            }
        }
        let mut cp_src = None;
        for cp in self.checkpoints.iter().rev() {
            if cp.ids.len() > best.0 && is_proper_prefix(&cp.ids, ids) {
                if let Some(src) = self.kv_source(&cp.ids, None) {
                    best = (cp.ids.len(), Base::Checkpoint(cp.name.clone()));
                    cp_src = Some(src);
                }
            }
        }
        let miss = self.diagnose(ids, best.0);
        let mut text_ids = None;
        if let Some((n, base, src, new)) = self.text_best(ids, best.0) {
            best = (n, base);
            cp_src = src;
            text_ids = Some(new);
        }
        let ids = text_ids.as_deref().unwrap_or(ids);

        let mut ops = Vec::new();
        // Keep the conversation we are switching away from. Not when continuing from snap: then live is the
        // same conversation with a non-canonical generated tail, which the client has already replaced.
        let switching = matches!(best.1, Base::Slot(_) | Base::Checkpoint(_) | Base::Reset);
        if switching {
            // slots this plan reads from
            let keep: Vec<String> = match (&best.1, &cp_src) {
                (Base::Slot(n), _) => vec![n.clone()],
                (_, Some(KvSource::Slot(n))) => vec![n.clone()],
                _ => vec![],
            };
            ops.extend(self.keep_live(&keep));
        }

        let (reused, base) = best.clone();
        let from = match &base {
            Base::Live => From::Live,
            Base::Snap => From::Snap,
            Base::Slot(name) => {
                ops.push(Op::Load(name.clone()));
                // touch: most recently used goes last
                let pos = self.slots.iter().position(|s| s.name == *name).unwrap();
                let s = self.slots.remove(pos);
                self.kv = kv_write(&self.kv, 0, &s.ids);
                self.slots.push(s);
                From::Live
            }
            Base::Checkpoint(name) => {
                let src = cp_src.clone().unwrap();
                ops.push(Op::LoadCheckpoint(name.clone(), src.clone()));
                let pos = self.checkpoints.iter().position(|c| c.name == *name).unwrap();
                let c = self.checkpoints.remove(pos);
                if src != KvSource::Live {
                    self.kv = kv_write(&self.kv, 0, &c.ids);
                }
                if let KvSource::Slot(sn) = &src {
                    if let Some(p) = self.slots.iter().position(|s| s.name == *sn) {
                        let s = self.slots.remove(p);
                        self.slots.push(s);
                    }
                }
                self.checkpoints.push(c);
                From::Live
            }
            Base::Reset => {
                if self.live.as_ref().map(|l| !l.is_empty()).unwrap_or(true) || self.snap.is_some() {
                    ops.push(Op::Reset);
                }
                self.kv.clear();
                From::Live
            }
        };
        if base == Base::Reset {
            self.snap = None;
        }
        let checkpoints = self.choose_checkpoints(ids, reused, mark.filter(|_| text_ids.is_none()));
        Plan { ops, base, from, reused, checkpoints, miss, text_ids }
    }

    /// Keeps the conversation `live` holds as a slot, before another state is put over its rows (a request that
    /// switches to another conversation, or a prefix borrowed from another sequence): the backend ops to run first.
    /// `keep`: slots that are about to be read. A conversation that continues a marked checkpoint is cheap to rebuild:
    /// two such slots at most, they go first, and one never takes the place of another conversation's slot.
    pub fn keep_live(&mut self, keep: &[String]) -> Vec<Op> {
        let mut ops = Vec::new();
        if self.max_slots == 0 {
            return ops;
        }
        let Some(live) = self.live.clone() else { return ops };
        if live.len() < self.save_min_tokens || self.slots.iter().any(|s| s.ids == live) {
            return ops;
        }
        // Check the irreducible cost before evicting even a single slot.
        if let Some(mem) = self.slot_memory {
            let kept = self
                .slots
                .iter()
                .filter(|s| keep.contains(&s.name))
                .map(|s| mem.bytes(s.ids.len()))
                .fold(0u64, u64::saturating_add);
            if kept.saturating_add(mem.bytes(live.len())) > mem.max {
                return ops;
            }
        }
        let marked = self.marked_prefixes.iter().any(|p| starts_with(&live, p));
        let oldest = |slots: &[Slot], marked: Option<bool>| {
            slots.iter().position(|s| !keep.contains(&s.name) && marked.is_none_or(|m| s.marked == m))
        };
        while marked && self.slots.iter().filter(|s| s.marked).count() >= MAX_MARKED {
            let Some(pos) = oldest(&self.slots, Some(true)) else { break };
            ops.push(Op::Drop(self.slots.remove(pos).name));
        }
        while self.slots.len() >= self.max_slots {
            // evict the least recently used slot that we are not about to read, marked ones first
            let pos = oldest(&self.slots, Some(true)).or_else(|| if marked { None } else { oldest(&self.slots, None) });
            let Some(pos) = pos else { break };
            ops.push(Op::Drop(self.slots.remove(pos).name));
        }
        if let Some(mem) = self.slot_memory {
            let need = mem.bytes(live.len());
            let used = |slots: &[Slot]| slots.iter().map(|s| mem.bytes(s.ids.len())).fold(0u64, u64::saturating_add);
            while used(&self.slots).saturating_add(need) > mem.max {
                let Some(pos) = oldest(&self.slots, None) else { break };
                ops.push(Op::Drop(self.slots.remove(pos).name));
            }
        }
        if self.slots.len() < self.max_slots {
            self.counter += 1;
            let name = format!("{}s{}", self.prefix, self.counter);
            ops.push(Op::Save(name.clone()));
            self.slots.push(Slot { name, ids: live, marked });
        }
        ops
    }

    /// `prefix` is where a client marked its messages (a checkpoint of this sequence, or one copied from another).
    pub fn note_marked(&mut self, prefix: &[u32]) {
        self.marked_prefixes.retain(|p| p != prefix);
        self.marked_prefixes.push(prefix.to_vec());
        if self.marked_prefixes.len() > 4 {
            self.marked_prefixes.remove(0);
        }
    }

    /// Whether checkpoint `name` was made at a client's mark.
    pub fn is_marked(&self, name: &str) -> bool {
        self.checkpoints.iter().any(|c| c.name == name && c.marked)
    }

    /// A slot the backend could not save: forget it.
    pub fn forget_slot(&mut self, name: &str) {
        self.slots.retain(|s| s.name != name);
    }

    /// The longest cached state longer than `exact` tokens whose bytes are a proper prefix of the prompt's (text
    /// match): its length and base, the KV source of a checkpoint, and the prompt as its tokens + the rest of the text.
    fn text_best(&self, ids: &[u32], exact: usize) -> Option<(usize, Base, Option<KvSource>, Vec<u32>)> {
        let tm = self.text.as_ref()?;
        let mut cands: Vec<(Base, &[u32])> = Vec::new();
        cands.extend(self.live.as_deref().map(|l| (Base::Live, l)));
        cands.extend(self.snap.as_deref().filter(|s| self.snap_usable(s)).map(|s| (Base::Snap, s)));
        cands.extend(self.slots.iter().rev().map(|s| (Base::Slot(s.name.clone()), s.ids.as_slice())));
        cands.extend(self.checkpoints.iter().rev().map(|c| (Base::Checkpoint(c.name.clone()), c.ids.as_slice())));
        cands.retain(|(_, c)| c.len() > exact && !is_proper_prefix(c, ids));
        if cands.is_empty() {
            return None;
        }
        // longest first (stable: live before snap before slots before checkpoints)
        cands.sort_by_key(|(_, c)| std::cmp::Reverse(c.len()));
        // The pads of an image are keys without text. The text match works on what follows the last image the cached
        // tokens hold, which must be the same tokens in the prompt (the images themselves are matched exactly), and
        // on a prompt that has no image after them.
        let is_key = crate::vision::prompt::is_key;
        for (base, c) in cands {
            let from = c.iter().rposition(|&t| is_key(t)).map_or(0, |k| k + 1);
            if from > 0 && (ids.len() <= from || ids[..from] != c[..from]) {
                continue;
            }
            if ids[from..].iter().any(|&t| is_key(t)) {
                continue;
            }
            let (ids_s, c_s) = (&ids[from..], &c[from..]);
            let (p, off) = tm.layout(ids_s);
            let src = match &base {
                Base::Checkpoint(_) => match self.kv_source(c, None) {
                    Some(s) => Some(s),
                    None => continue,
                },
                _ => None,
            };
            if let Some(rest) = tm.prefix(c_s, ids_s, &p, &off).and_then(|pos| tm.rest(&p, pos)) {
                // a non-canonical state is longer than the prompt's own tokens: it must leave room for a token
                if c.len() + rest.len() < self.capacity {
                    return Some((c.len(), base, src, [c, &rest].concat()));
                }
            }
        }
        None
    }

    /// Positions in `ids` (past `reused`) to save checkpoints at.
    fn choose_checkpoints(&mut self, ids: &[u32], reused: usize, mark: Option<usize>) -> Vec<(usize, String)> {
        self.pending.clear();
        self.pending_mark = None;
        let Some(cfg) = &self.cp else { return vec![] };
        let mut at: Vec<usize> = Vec::new();
        if let Some(b) = cfg.boundary {
            // the first message starts worth a checkpoint: short messages before a long one do not use them up
            let starts = ids.iter().enumerate().skip(1).filter(|(_, &t)| t == b).map(|(i, _)| i);
            at.extend(starts.filter(|&p| p >= cfg.min_tokens).take(cfg.boundaries));
        }
        if cfg.every > 0 {
            // periodic positions, except next to a message boundary (that checkpoint serves the same prompts)
            let near = |p: usize| at.iter().any(|&b| b.abs_diff(p) < cfg.every / 4);
            let periodic: Vec<usize> =
                (1..).map(|k| k * cfg.every).take_while(|&p| p < ids.len()).filter(|&p| !near(p)).collect();
            at.extend(periodic);
        }
        // the client's mark: whatever `min_tokens` says, and next to a boundary too (it is the one the client asked for)
        let mark = mark.filter(|&p| p > 0 && p < ids.len());
        at.extend(mark);
        at.sort_unstable();
        at.dedup();
        let mut out = Vec::new();
        for p in at {
            if p <= reused || p >= ids.len() || (p < cfg.min_tokens && Some(p) != mark) {
                continue;
            }
            if self.checkpoints.iter().any(|c| c.ids.len() == p && starts_with(ids, &c.ids)) {
                continue;
            }
            self.cp_counter += 1;
            let name = format!("{}c{}", self.prefix, self.cp_counter);
            out.push((p - reused, name.clone()));
            if Some(p) == mark {
                self.pending_mark = Some(name.clone());
            }
            self.pending.push((p, name));
        }
        out
    }

    /// Records the checkpoints the backend saved during the gen of `ids` (name, host bytes), then drops checkpoints
    /// beyond the memory cap (least recently used first) and those whose KV rows no longer exist anywhere. Returns
    /// the names to drop in the backend (including saved names that were not requested).
    pub fn checkpoints_saved(&mut self, ids: &[u32], saved: &[(String, u64)]) -> Vec<String> {
        let mut drop = Vec::new();
        let pending = std::mem::take(&mut self.pending);
        let mark = self.pending_mark.take();
        for (name, bytes) in saved {
            match pending.iter().find(|p| p.1 == *name) {
                Some(&(at, _)) if at < ids.len() && self.cp.is_some() => {
                    // (already recorded when it was saved: `checkpoint_saved_now`)
                    if !self.checkpoints.iter().any(|c| c.name == *name) {
                        let marked = mark.as_deref() == Some(name.as_str());
                        if marked {
                            self.note_marked(&ids[..at]);
                        }
                        self.checkpoints.push(Checkpoint {
                            name: name.clone(),
                            ids: ids[..at].to_vec(),
                            bytes: *bytes,
                            marked,
                        })
                    }
                }
                _ => drop.push(name.clone()),
            }
        }
        drop.extend(self.prune());
        drop
    }

    /// Drops the checkpoints whose KV rows exist nowhere (KV buffers, slots, snap) and those beyond the memory
    /// cap (least recently used first). Returns their names.
    pub fn prune(&mut self) -> Vec<String> {
        let mut drop = Vec::new();
        let mut i = 0;
        while i < self.checkpoints.len() {
            if self.kv_source(&self.checkpoints[i].ids, None).is_none() {
                drop.push(self.checkpoints.remove(i).name);
            } else {
                i += 1;
            }
        }
        // at most MAX_MARKED marked ones (the oldest go)
        while self.checkpoints.iter().filter(|c| c.marked).count() > MAX_MARKED {
            let pos = self.checkpoints.iter().position(|c| c.marked).unwrap();
            drop.push(self.checkpoints.remove(pos).name);
        }
        // over the memory cap: the oldest use first. The marked ones (two at most) are not counted: they neither push out
        // the others nor are pushed out by them (measured: the chat that made the mark lost it to its own checkpoints
        // two turns later, and the next new chat read the whole list again).
        let cap = self.cp.as_ref().map(|c| c.max_bytes).unwrap_or(0);
        let unmarked = |s: &Self| s.checkpoints.iter().filter(|c| !c.marked).map(|c| c.bytes).sum::<u64>();
        while unmarked(self) > cap {
            let Some(pos) = self.checkpoints.iter().position(|c| !c.marked) else { break };
            drop.push(self.checkpoints.remove(pos).name);
        }
        drop
    }

    /// The longest common prefix of `ids` with any cached state, when longer than `reused` (or when nothing was
    /// reused and some state exists).
    fn diagnose(&self, ids: &[u32], reused: usize) -> Option<Miss> {
        let mut cands: Vec<(String, &[u32])> = Vec::new();
        if let Some(l) = self.live.as_deref().filter(|l| !l.is_empty()) {
            cands.push(("live".into(), l));
        }
        if let Some(s) = self.snap.as_deref().filter(|s| !s.is_empty()) {
            cands.push(("snap".into(), s));
        }
        for s in &self.slots {
            cands.push((format!("slot:{}", s.name), &s.ids));
        }
        for c in &self.checkpoints {
            cands.push((format!("checkpoint:{}", c.name), &c.ids));
        }
        // the first of the longest (live before snap before slots before checkpoints)
        let (name, cand, n) = cands.into_iter().map(|(n, c)| (n, c, lcp(ids, c))).rev().max_by_key(|x| x.2)?;
        if n <= reused && reused > 0 {
            return None;
        }
        let detail = if n == ids.len() && n == cand.len() {
            "identical prompt (its last token is prefilled again: a recurrent state cannot be rewound)".to_string()
        } else if n == cand.len() {
            "the cached state is a prefix but its KV rows were overwritten".to_string()
        } else if n == ids.len() {
            "the prompt is a prefix of the cached state (a recurrent state cannot be rewound)".to_string()
        } else {
            self.describe(ids, cand, n)
        };
        Some(Miss { lcp: n, with: format!("{name} ({} tokens)", cand.len()), detail })
    }

    /// What differs at token `at` between the prompt and a cached state.
    fn describe(&self, ids: &[u32], cand: &[u32], at: usize) -> String {
        let block = self.cp.as_ref().and_then(|c| c.boundary).map(|b| {
            let starts: Vec<usize> = ids[..at].iter().enumerate().filter(|(_, &t)| t == b).map(|(i, _)| i).collect();
            (starts.len().saturating_sub(1), starts.last().copied())
        });
        let Some(Decoder(dec)) = &self.decoder else {
            return match block {
                Some((k, _)) => format!("diverges at token {at} (message {k})"),
                None => format!("diverges at token {at}"),
            };
        };
        let effort = |t: &[u32]| {
            let s = dec(&t[..t.len().min(16)]);
            s.split("Reasoning effort is set to ").nth(1).map(|r| r.split('.').next().unwrap_or("").to_string())
        };
        if let (Some(a), Some(b)) = (effort(ids), effort(cand)) {
            if a != b {
                return format!("reasoning effort differs (cached {b}, new {a}): the first line of the prompt");
            }
        }
        let role = match block {
            Some((k, Some(s))) => format!(" in message {k} ({})", dec(&ids[s + 1..(s + 2).min(ids.len())]).trim()),
            Some((k, None)) => format!(" in message {k}"),
            None => String::new(),
        };
        if !self.log_prompts {
            return format!("diverges at token {at}{role}");
        }
        let w = 12;
        let before = dec(&ids[at.saturating_sub(w)..at]);
        let new = dec(&ids[at..(at + w).min(ids.len())]);
        let old = dec(&cand[at..(at + w).min(cand.len())]);
        format!("diverges at token {at}{role}: after {before:?} new {new:?} vs cached {old:?}")
    }

    /// After a successful gen of prompt `ids` that produced `generated` (EOS included). `context` is the runner's
    /// reported live length, used as a consistency check.
    pub fn after_gen(&mut self, ids: &[u32], generated: &[u32], context: Option<usize>) {
        self.after_gen_resumed(ids, generated, context, 0)
    }

    /// As `after_gen`, for a response the backend generated in two parts (the thinking budget, `crate::scheduler`): the
    /// second continued live with `generated[..resumed]`, so snap is the state after that prefill.
    pub fn after_gen_resumed(&mut self, ids: &[u32], generated: &[u32], context: Option<usize>, resumed: usize) {
        let mut live = ids.to_vec();
        if generated.len() > 1 {
            live.extend_from_slice(&generated[..generated.len() - 1]);
        }
        self.snap = Some(live[..ids.len() + resumed.min(generated.len().saturating_sub(1))].to_vec());
        if let Some(c) = context {
            if c != live.len() {
                tracing::warn!("runner context {c} != tracked live length {}; live state marked unknown", live.len());
                self.live = None;
                self.kv.clear();
                return;
            }
        }
        // rows past live may hold rejected MTP drafts
        self.kv = live.clone();
        self.live = Some(live);
    }

    /// The runner state is unknown (failed gen / failed op) but slots and checkpoints are intact.
    pub fn invalidate(&mut self) {
        self.live = None;
        self.snap = None;
        self.kv.clear();
    }

    /// Runner restarted: everything is gone (live/snap empty, no slots, no checkpoints).
    pub fn lost_all(&mut self) {
        self.live = Some(vec![]);
        self.snap = None;
        self.slots.clear();
        self.checkpoints.clear();
        self.pending.clear();
        self.kv.clear();
    }

    /// After the backend's KV capacity changed to `capacity` (`Backend::resize`), which kept the KV rows of the first
    /// `kept` tokens (live): slots, checkpoints and snap holding more tokens than the capacity are gone, as are the
    /// rows past `kept`; checkpoints whose KV rows now exist nowhere are dropped too. Returns the names to drop in
    /// the backend (it already dropped those that no longer fit).
    pub fn resized(&mut self, capacity: usize, kept: usize) -> Vec<String> {
        self.capacity = capacity;
        self.kv.truncate(kept);
        if self.snap.as_ref().is_some_and(|s| s.len() > capacity) {
            self.snap = None;
        }
        let mut drop: Vec<String> = Vec::new();
        drop.extend(self.slots.iter().filter(|s| s.ids.len() > capacity).map(|s| s.name.clone()));
        drop.extend(self.checkpoints.iter().filter(|c| c.ids.len() > capacity).map(|c| c.name.clone()));
        self.slots.retain(|s| s.ids.len() <= capacity);
        self.checkpoints.retain(|c| c.ids.len() <= capacity);
        drop.extend(self.prune());
        drop
    }

    /// After an explicit reset succeeded.
    pub fn did_reset(&mut self) {
        self.live = Some(vec![]);
        self.snap = None;
        self.kv.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(a: u32, n: u32) -> Vec<u32> {
        (a..a + n).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    #[test]
    fn fresh_then_live_then_snap() {
        let mut c = StateCache::new(4, 100);
        let p1 = seq(0, 50);
        let plan = c.plan(&p1);
        assert_eq!(plan, Plan::simple(vec![], Base::Reset, From::Live, 0));
        let g1 = vec![900, 901, 248046];
        c.after_gen(&p1, &g1, Some(52));

        // canonical continuation: prompt + generated[..-1] + rest
        let p2 = cat(&[&p1, &[900, 901], &[248046, 7, 8]]);
        let plan = c.plan(&p2);
        assert_eq!((plan.base.clone(), plan.from, plan.reused, plan.ops.clone()), (Base::Live, From::Live, 52, vec![]));
        c.after_gen(&p2, &[5, 248046], Some(p2.len() + 1));

        // non-canonical re-render of the reply: only snap (= p2) matches
        let p3 = cat(&[&p2, &[77, 78]]);
        let plan = c.plan(&p3);
        assert_eq!((plan.base, plan.from, plan.reused, plan.ops), (Base::Snap, From::Snap, p2.len(), vec![]));
    }

    /// With several sequences the snap holds no KV rows: it serves only while the KV buffers still hold its tokens,
    /// and names carry the sequence.
    #[test]
    fn light_snap_needs_the_rows() {
        let base = StateCache::new(4, 10);
        let mut c = base.for_sequence(1, 2);
        let p1 = seq(0, 50);
        c.plan(&p1);
        c.after_gen(&p1, &[900, 901, 248046], Some(52));
        // a non-canonical reply: snap (rows still in the KV buffers)
        let p2 = cat(&[&p1, &[77, 78]]);
        let plan = c.plan(&p2);
        assert_eq!((plan.base, plan.reused), (Base::Snap, 50));
        c.after_gen(&p2, &[5, 248046], Some(53));
        // another conversation overwrites the rows; then the first one's snap is no longer usable
        let other = seq(5000, 40);
        let plan = c.plan(&other);
        assert_eq!(plan.base, Base::Reset);
        c.after_gen(&other, &[1, 248046], Some(41));
        let back = cat(&[&p2, &[66]]);
        let plan = c.plan(&back);
        assert_ne!(plan.base, Base::Snap);
        assert!(c.slot_names().iter().all(|n| n.starts_with("q1.")), "{:?}", c.slot_names());
        assert_eq!(base.for_sequence(0, 1).prefix, "");
    }

    /// Slots that are large count by their bytes: the oldest go first, and one beyond the whole budget is not kept.
    #[test]
    fn slots_are_limited_by_their_memory() {
        let mut c = StateCache::new(4, 100).with_slot_memory(10, 3000);
        for (k, n) in [(0, 100), (1000, 100)] {
            let p = seq(k, n);
            c.plan(&p);
            c.after_gen(&p, &[1, 248046], None);
        }
        // the first conversation is a slot (about 1,020 bytes); the second is live
        assert_eq!(c.slot_names().len(), 1);
        let third = seq(2000, 150);
        let plan = c.plan(&third);
        assert!(matches!(plan.ops.first(), Some(Op::Save(_))), "{:?}", plan.ops);
        c.after_gen(&third, &[1, 248046], None);
        assert_eq!(c.slot_names().len(), 2, "about 2,040 of 3,000 bytes");
        let before = c.slot_names();
        c.slot_memory = Some(SlotMemory { per_token: 10, ring_per_token: 0, ring_max_tokens: 0, max: 2400 });
        assert!(c.keep_live(&before[1..]).is_empty());
        assert_eq!(c.slot_names(), before);
        c.slot_memory = Some(SlotMemory { per_token: 10, ring_per_token: 0, ring_max_tokens: 0, max: 3000 });
        // the third (about 1,520 bytes) is saved: the oldest slot goes to make room
        let fourth = seq(4000, 150);
        let plan = c.plan(&fourth);
        assert!(plan.ops.iter().any(|o| matches!(o, Op::Drop(_))), "{:?}", plan.ops);
        assert_eq!(c.slot_names().len(), 2);
        // a conversation larger than the whole budget is not kept
        c.after_gen(&fourth, &[1, 248046], None);
        let huge = seq(9000, 400);
        c.plan(&huge);
        c.after_gen(&huge, &[1, 248046], None);
        let next = seq(12000, 120);
        let plan = c.plan(&next);
        assert!(!plan.ops.iter().any(|o| matches!(o, Op::Save(_))), "{:?}", plan.ops);
    }

    #[test]
    fn slot_memory_includes_per_slot_rings_capped_at_window() {
        // 10 bytes/token global + 20 bytes/token ring capped at 50 tokens => ring max 1,000 bytes.
        // `after_gen(&p, &[1, 248046], None)` appends 1 token (`live = prompt + [1]`):
        // 101 tokens => 101*10 + 50*20 = 2,010 bytes; 41 tokens => 41*10 + 41*20 = 1,230 bytes.
        let mut c = StateCache::new(4, 10).with_slot_memory(10, 3240).with_slot_rings(20, 50);
        let first = seq(0, 100);
        c.plan(&first);
        c.after_gen(&first, &[1, 248046], None);
        // Save first (2,010 bytes).
        let second = seq(1000, 40);
        let plan = c.plan(&second);
        assert!(matches!(plan.ops.first(), Some(Op::Save(_))), "{:?}", plan.ops);
        assert_eq!(c.slot_names().len(), 1);
        c.after_gen(&second, &[1, 248046], None);
        // Saving second (1,230 bytes) beside first (2,010 bytes): 3,240 == budget, no eviction.
        let third = seq(2000, 40);
        let plan = c.plan(&third);
        assert!(!plan.ops.iter().any(|o| matches!(o, Op::Drop(_))), "{:?}", plan.ops);
        assert_eq!(c.slot_names().len(), 2);
        c.after_gen(&third, &[1, 248046], None);
        // Saving third (1,230 bytes) would reach 4,470 > 3,240, so oldest slot (first, 2,010 bytes) is dropped.
        let fourth = seq(3000, 40);
        let plan = c.plan(&fourth);
        assert!(plan.ops.iter().any(|o| matches!(o, Op::Drop(_))), "{:?}", plan.ops);
        assert_eq!(c.slot_names().len(), 2);
        // Irreducible check: keeping a 1,230-byte slot plus a 2,110-byte live state (111 tokens) exceeds 3,240 bytes.
        let mut c2 = StateCache::new(4, 10).with_slot_memory(10, 3240).with_slot_rings(20, 50);
        let s = seq(0, 40);
        c2.plan(&s);
        c2.after_gen(&s, &[1, 248046], None);
        let big = seq(1000, 110);
        c2.plan(&big);
        c2.after_gen(&big, &[1, 248046], None);
        let keep = c2.slot_names();
        assert_eq!(keep.len(), 1);
        assert!(c2.keep_live(&keep).is_empty());
        assert_eq!(c2.slot_names(), keep);
    }

    #[test]
    fn identical_prompt_needs_reset() {
        let mut c = StateCache::new(4, 1000);
        let p = seq(0, 10);
        c.plan(&p);
        c.after_gen(&p, &[1], Some(10));
        // same prompt again: snap == ids is not a *proper* prefix; live (= p) neither
        let plan = c.plan(&p);
        assert_eq!(plan.base, Base::Reset);
        assert_eq!(plan.ops, vec![Op::Reset]);
        assert_eq!(plan.reused, 0);
    }

    #[test]
    fn aux_request_saves_and_resumes_main() {
        let mut c = StateCache::new(2, 100);
        let main1 = seq(0, 500);
        c.plan(&main1);
        c.after_gen(&main1, &[600, 601, 248046], None);
        let main_live = cat(&[&main1, &[600, 601]]);

        // auxiliary request with a different system prompt -> save live, reset
        let aux = seq(10_000, 30);
        let plan = c.plan(&aux);
        assert_eq!(plan.ops, vec![Op::Save("s1".into()), Op::Reset]);
        assert_eq!(plan.base, Base::Reset);
        c.after_gen(&aux, &[1, 248046], None);

        // main conversation continues -> load s1 (aux live is short: not saved)
        let main2 = cat(&[&main_live, &[248046, 42, 43]]);
        let plan = c.plan(&main2);
        assert_eq!(plan.ops, vec![Op::Load("s1".into())]);
        assert_eq!((plan.base, plan.from, plan.reused), (Base::Slot("s1".into()), From::Live, main_live.len()));
        c.after_gen(&main2, &[9, 248046], None);

        // second long conversation arrives -> main saved as s2; then a third -> LRU evicts s1 (older)
        let other = seq(50_000, 300);
        let plan = c.plan(&other);
        assert_eq!(plan.ops, vec![Op::Save("s2".into()), Op::Reset]);
        c.after_gen(&other, &[3, 248046], None);
        let third = seq(70_000, 300);
        let plan = c.plan(&third);
        assert_eq!(plan.ops, vec![Op::Drop("s1".into()), Op::Save("s3".into()), Op::Reset]);
        assert_eq!(c.slot_names(), vec!["s2", "s3"]);
        c.after_gen(&third, &[3, 248046], None);

        // back to main: s2 is the longest prefix
        let main3 = cat(&[&main2, &[9], &[248046, 1, 2]]);
        let plan = c.plan(&main3);
        assert_eq!(plan.base, Base::Slot("s2".into()));
        // third (live, 300 tokens) saved first; evicting the LRU slot that is not the one being loaded (s3)
        assert_eq!(plan.ops, vec![Op::Drop("s3".into()), Op::Save("s4".into()), Op::Load("s2".into())]);
        assert_eq!(c.slot_names(), vec!["s4", "s2"]);
    }

    #[test]
    fn longest_prefix_wins_and_snap_does_not_save() {
        let mut c = StateCache::new(4, 10);
        let a = seq(0, 100);
        c.plan(&a);
        c.after_gen(&a, &[1, 2, 248046], None);
        // continue from snap (reply re-rendered differently): live is NOT saved
        let b = cat(&[&a, &[5, 5, 5]]);
        let plan = c.plan(&b);
        assert_eq!((plan.base, plan.ops), (Base::Snap, vec![]));
        c.after_gen(&b, &[248046], None);
        // live == b exactly (generated only EOS) -> a longer prompt matches live
        let d = cat(&[&b, &[6]]);
        let plan = c.plan(&d);
        assert_eq!((plan.base, plan.reused), (Base::Live, b.len()));
    }

    #[test]
    fn unknown_live_forces_reset_but_keeps_slots() {
        let mut c = StateCache::new(4, 10);
        let a = seq(0, 100);
        c.plan(&a);
        c.after_gen(&a, &[1, 248046], None);
        let x = seq(1000, 20);
        assert_eq!(c.plan(&x).ops, vec![Op::Save("s1".into()), Op::Reset]);
        c.invalidate();
        let a2 = cat(&[&a, &[1, 2]]);
        let plan = c.plan(&a2);
        assert_eq!(plan.ops, vec![Op::Load("s1".into())]);
        assert_eq!(plan.reused, 101);
    }
    const B: u32 = 9_000; // message start token

    fn cp_cache(slots: usize, cap_cps: u64) -> StateCache {
        StateCache::new(slots, 10).with_checkpoints(CheckpointConfig {
            boundary: Some(B),
            boundaries: 2,
            every: 0,
            min_tokens: 5,
            max_bytes: cap_cps * 64,
        })
    }

    /// [B tools(n) B system(m) B user...]
    fn prompt(tools: u32, sys: u32, user: u32) -> Vec<u32> {
        cat(&[
            &[B],
            &seq(100 + tools * 10_000, 40),
            &[B],
            &seq(1000 + sys * 100, 30),
            &[B],
            &seq(5000 + user * 100, 20),
        ])
    }

    /// gen of `ids` with the planned checkpoints all saved (64 bytes each); returns the drops
    fn run(c: &mut StateCache, ids: &[u32]) -> (Plan, Vec<String>) {
        let plan = c.plan(ids);
        let saved: Vec<(String, u64)> = plan.checkpoints.iter().map(|(_, n)| (n.clone(), 64)).collect();
        c.after_gen(ids, &[7, 248046], None);
        let drops = c.checkpoints_saved(ids, &saved);
        (plan, drops)
    }

    #[test]
    fn checkpoint_at_message_starts_serves_a_new_session() {
        let mut c = cp_cache(4, 10);
        let a = prompt(0, 0, 0);
        let (plan, _) = run(&mut c, &a);
        // message 1 starts at 41, message 2 at 72; remainder offsets relative to reused = 0
        assert_eq!(plan.checkpoints, vec![(41, "c1".to_string()), (72, "c2".to_string())]);
        assert_eq!(c.checkpoint_names(), vec!["c1", "c2"]);
        // new session: same tools + system prompt, other user message -> checkpoint c2 over the KV rows in place
        let b = prompt(0, 0, 1);
        let (plan, _) = run(&mut c, &b);
        assert_eq!(plan.base, Base::Checkpoint("c2".into()));
        assert_eq!(plan.reused, 72);
        assert_eq!(plan.ops, vec![Op::Save("s1".into()), Op::LoadCheckpoint("c2".into(), KvSource::Live)]);
        assert!(plan.checkpoints.is_empty(), "no new checkpoint below the reused prefix");
        let m = plan.miss.unwrap();
        assert_eq!((m.lcp, m.with.as_str()), (73, "live (94 tokens)"));
        // same tools, other system prompt (git status changed) -> c1
        let d = prompt(0, 1, 2);
        let (plan, _) = run(&mut c, &d);
        assert_eq!((plan.base, plan.reused), (Base::Checkpoint("c1".into()), 41));
        assert_eq!(plan.checkpoints, vec![(72 - 41, "c3".to_string())]);
    }

    #[test]
    fn short_messages_do_not_use_up_the_checkpoints() {
        let mut c = cp_cache(4, 10);
        // three short messages (starts 2 and 4 lie below min_tokens = 5), then a long one and a request about it
        let ask = |q: u32| -> Vec<u32> {
            let mut v = vec![B, 1, B, 2, B, 3, B];
            v.extend(100..160);
            v.extend([B, q]);
            v
        };
        let (plan, _) = run(&mut c, &ask(7));
        assert_eq!(plan.checkpoints.iter().map(|x| x.0).collect::<Vec<_>>(), vec![6, 67]);
        // another request about the same text reads only the request
        let (plan, _) = run(&mut c, &ask(8));
        assert_eq!(plan.reused, 67);
    }

    #[test]
    fn checkpoint_kv_from_a_slot_after_an_aux_request() {
        let mut c = cp_cache(4, 10);
        let a = prompt(0, 0, 0);
        run(&mut c, &a);
        // auxiliary request overwrites the KV rows; live A goes into slot s1
        let aux = seq(70_000, 30);
        let (plan, _) = run(&mut c, &aux);
        assert_eq!(plan.ops, vec![Op::Save("s1".into()), Op::Reset]);
        assert_eq!(c.checkpoint_names(), vec!["c1", "c2"], "kept: slot s1 holds their KV rows");
        let b = prompt(0, 0, 1);
        let (plan, _) = run(&mut c, &b);
        // (the aux live is saved too: --slot-min-tokens 10 here)
        assert_eq!(plan.ops, vec![Op::Save("s2".into()), Op::LoadCheckpoint("c2".into(), KvSource::Slot("s1".into()))]);
        assert_eq!(plan.reused, 72);
    }

    #[test]
    fn checkpoint_without_kv_rows_is_dropped() {
        let mut c = cp_cache(0, 10);
        let a = prompt(0, 0, 0);
        run(&mut c, &a);
        let aux = seq(70_000, 30);
        let (_, drops) = run(&mut c, &aux);
        assert_eq!(drops, vec!["c1", "c2"]);
        assert!(c.checkpoint_names().is_empty());
        let b = prompt(0, 0, 1);
        let plan = c.plan(&b);
        assert_eq!((plan.base, plan.reused), (Base::Reset, 0));
        assert_eq!(plan.miss.unwrap().with, "live (31 tokens)");
    }

    #[test]
    fn checkpoints_lru_within_the_memory_cap() {
        let mut c = cp_cache(8, 3);
        run(&mut c, &prompt(0, 0, 0)); // c1 c2
        run(&mut c, &prompt(0, 0, 1)); // reuses c2 (touched)
        let (_, drops) = run(&mut c, &prompt(1, 0, 0)); // other tools: c3 c4 -> over the cap of 3
        assert_eq!(drops, vec!["c1"]);
        assert_eq!(c.checkpoint_names(), vec!["c2", "c3", "c4"]);
        assert_eq!(c.checkpoint_bytes(), 3 * 64);
    }

    #[test]
    fn periodic_checkpoints_and_identical_prompts() {
        let mut c = StateCache::new(4, 10).with_checkpoints(CheckpointConfig {
            boundary: None,
            boundaries: 0,
            every: 100,
            min_tokens: 0,
            max_bytes: 1 << 20,
        });
        let a = seq(0, 250);
        let (plan, _) = run(&mut c, &a);
        assert_eq!(plan.checkpoints, vec![(100, "c1".to_string()), (200, "c2".to_string())]);
        // the same prompt again (a retry): live / snap cannot be rewound, checkpoint c2 can
        let plan = c.plan(&a);
        assert_eq!((plan.base, plan.reused), (Base::Checkpoint("c2".into()), 200));
        let m = plan.miss.unwrap();
        assert_eq!((m.lcp, m.with.as_str()), (250, "live (251 tokens)"));
        assert!(m.detail.contains("cannot be rewound"), "{}", m.detail);
    }

    #[test]
    fn periodic_checkpoint_next_to_a_boundary_is_skipped() {
        let mut c = StateCache::new(4, 10).with_checkpoints(CheckpointConfig {
            boundary: Some(B),
            boundaries: 2,
            every: 100,
            min_tokens: 0,
            max_bytes: 1 << 20,
        });
        let mut a = seq(0, 350);
        a[0] = B;
        a[190] = B; // periodic 200 is within every / 4 of it
        let plan = c.plan(&a);
        let at: Vec<usize> = plan.checkpoints.iter().map(|c| c.0).collect();
        assert_eq!(at, vec![100, 190, 300]);
    }

    #[test]
    fn resize_drops_what_no_longer_fits() {
        let mut c = cp_cache(4, 10).with_capacity(1000);
        let a = prompt(0, 0, 0); // 93 tokens, checkpoints at 41 and 72
        run(&mut c, &a);
        let long = seq(70_000, 300);
        run(&mut c, &long); // live a (94 tokens) saved as s1; c1, c2 keep their KV rows in s1
        let live = c.live().unwrap().len();
        assert!(c.resized(400, live).is_empty());
        assert_eq!((c.capacity(), c.slot_names().len(), c.checkpoint_names().len()), (400, 1, 2));
        // to 80 tokens (after a reset: live 301 would not fit): s1 goes, and with it the KV rows of c1 / c2
        c.did_reset();
        let drops = c.resized(80, 0);
        assert_eq!(drops, vec!["s1", "c1", "c2"], "c1 / c2 lost their KV source s1");
        assert!(c.slot_names().is_empty() && c.checkpoint_names().is_empty());
        // the continuation of live after a resize that kept it is still served from live
        let mut c = StateCache::new(4, 10).with_capacity(1000);
        let p = seq(0, 50);
        c.plan(&p);
        c.after_gen(&p, &[1, 2, 248046], Some(52));
        c.resized(4096, 52);
        let next = cat(&[&p, &[1, 2], &[248046, 9]]);
        assert_eq!((c.plan(&next).base, c.capacity()), (Base::Live, 4096));
    }

    #[test]
    fn miss_diagnostics_name_the_divergence() {
        for log_prompts in [false, true] {
            let dec = Decoder(Arc::new(|ids: &[u32]| ids.iter().map(|t| format!("<{t}>")).collect::<String>()));
            let mut c = cp_cache(4, 10).with_decoder(dec, log_prompts);
            run(&mut c, &prompt(0, 0, 0));
            let b = cat(&[&prompt(0, 0, 0)[..50], &[1, 2, 3]]);
            let plan = c.plan(&b);
            assert_eq!(plan.reused, 41);
            let m = plan.miss.unwrap();
            assert_eq!(m.lcp, 50);
            if log_prompts {
                assert!(m.detail.starts_with("diverges at token 50 in message 1 (<1000>): after"), "{}", m.detail);
            } else {
                // no prompt text unless asked for
                assert_eq!(m.detail, "diverges at token 50 in message 1 (<1000>)");
            }
        }
    }
}

#[cfg(test)]
#[path = "cache_mark_tests.rs"]
mod mark_tests;
