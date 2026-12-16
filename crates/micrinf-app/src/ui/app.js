'use strict';
// Micrinf chat page. The conversation, the queue and the live stats live here; the app process streams
// replies (window.micrinf receives batches of events) and attaches to / starts the server.

const $ = (id) => document.getElementById(id);
// UI language: Settings › Language (top right: ko | en), else Korean when the system's preferred language is Korean,
// else English. Changing it applies at once (applyLocale + the open screens re-rendered).
const SYS_KO = /^ko\b/i.test(navigator.language || '');
// the update note: the Mac keeps the files an update no longer needs, Linux removes them after the verified update
const SYS_MAC = /Mac/i.test(navigator.platform || navigator.userAgent || '');
const UPDATE_NOTE = () => SYS_MAC
  ? tr('Existing files are checked before the download. Older files no longer needed are kept.', '먼저 기존 파일을 확인하고 필요한 파일만 받습니다. 더 이상 사용하지 않는 파일은 그대로 둡니다.')
  : tr('Existing files are checked before the download. Older files no longer needed are deleted after the update is verified.', '먼저 기존 파일을 확인하고 필요한 파일만 받습니다. 더 이상 사용하지 않는 파일은 업데이트를 확인한 뒤 삭제합니다.');
let KO = SYS_KO;
const tr = (en, ko) => (KO ? ko : en);
const post = (o) => window.ipc.postMessage(JSON.stringify(o));
const now = () => performance.now() / 1000;

const S = {
  ready: false,        // the server answers and the model is loaded
  conn: null,          // last connection event
  history: [],         // OpenAI messages: {role, content[, reasoning_content]}
  queue: [],           // texts waiting for their turn
  paused: false,       // the queue waits after an error (Enter resumes)
  hold: null,          // timer: the queue continues 1 s after a stopped reply
  busy: null,          // the running turn
  nextId: 1,
  effort: 'off',        // this chat's effort (remembered: the next chat and the next start use it)
  lastEffort: null,     // the effort chosen last (a new chat starts with it)
  ctx: 0,              // prompt + reply tokens of the last turn
  lastDone: '',        // the ✓ line of the last turn (kept in the status bar)
  settings: null,      // the saved settings
  // the saved chat (~/.micrinf/chats/<id>.json, written after every turn)
  chatId: null, chatCreated: 0, chatTitle: '', parent: null,
  pending: null,       // a message held for Compact / a larger context, then sent
  resend: false,       // resend after the server restarts with a larger context
  lastAsstEl: null,    // the element of the last reply
  // the one-line context notice under the input (thresholds from the app: chat::NOTICE_AT / COMPACT_AT)
  levels: { notice: 0.8, compact: 0.9 },
  notice: false,       // 80 % or more of the context in use
  full: false,         // the context is full and auto-compact did not apply
  compacting: null,    // the status line of an automatic compaction
  flash: null,         // a passing message (the result of a context change)
  ctxChanging: false,  // a context change is in progress: the queue waits for it
};

const input = $('input'), scroller = $('scroll'), logEl = $('log');

// ---------------------------------------------------------------- formatting

function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function secs(s) {
  if (s < 60) return s.toFixed(1) + 's';
  const m = Math.floor(s / 60);
  return `${m}m${String(Math.floor(s - m * 60)).padStart(2, '0')}s`;
}
function rate(n, dt) {
  return dt > 0.05 && n > 1 ? `${(n / dt).toFixed(1)} tok/s` : '– tok/s';
}
// ---- the stats line under a reply (as micrinf-server timing.rs: done_line, live_line, totals_line)
// `15.5s | Thinking 9.3 s | Prefill 412.8(~500.2) T/s (980 toks/ 2048 cached) | Gen 34.6(~44.3) T/s (240 toks)`
const LIVE_MIN_S = 0.2; // decode seconds before the live line shows the rate
function tcount(n) {
  if (n < 1000) return String(n);
  return n < 1e6 ? `${(n / 1e3).toFixed(1)}K` : `${(n / 1e6).toFixed(1)}M`;
}
function fmtRate(avg, max, n, count) {
  if (!n || !(avg > 0) || !Number.isFinite(avg)) return `– (${count})`;
  return `${avg.toFixed(1)}(~${Math.max(max || 0, avg).toFixed(1)}) T/s (${count})`;
}
// (a few new tokens behind a cached conversation take a fixed time, not a rate: no figure for them)
const PREFILL_RATE_MIN = 256;
const prefillField = (m) => {
  const of = m.prefilling && m.prefill_total ? ` of ${m.prefill_total}` : ''; // while the prompt is read
  const count = `${m.prefill_tokens || 0}${of} toks/ ${m.cached_tokens || 0} cached`;
  return 'Prefill ' + (m.prefill_tokens < PREFILL_RATE_MIN ? `(${count})` : fmtRate(m.prefill_tok_s, m.prefill_tok_s_max, m.prefill_tokens, count));
};
const genField = (m) => 'Gen ' + fmtRate(m.gen_tok_s, m.gen_tok_s_max, m.gen_tokens, `${m.gen_tokens || 0} toks`);
function statsLine(m) {
  const parts = [secs(m.duration_s)];
  if (m.thinking_s != null) parts.push(`Thinking ${m.thinking_s.toFixed(1)} s`);
  parts.push(prefillField(m), genField(m));
  return parts.join(' | ');
}
// a reply being generated: the same fields as they become known, the time counting up
function liveStatsLine(m, elapsed) {
  const parts = [secs(elapsed)];
  if (m.thinking_s != null) parts.push(`Thinking ${m.thinking_s.toFixed(1)} s`);
  parts.push(m.prefilling && !(m.prefill_tokens > 0 && m.prefill_tok_s > 0) ? 'Prefill …' + (m.prefill_total ? ` (${m.prefill_total} toks)` : '') : prefillField(m));
  if (m.gen_tokens > 0) parts.push(m.decode_s >= LIVE_MIN_S ? genField(m) : 'Gen …');
  return parts.join(' | ');
}
// several turns: tokens and seconds summed, max = the best turn's
function totalsLine(list) {
  const t = { prefill_tokens: 0, cached_tokens: 0, prefill_s: 0, pmax: 0, gen_tokens: 0, decode_s: 0, gmax: 0, duration_s: 0, think: null };
  for (const m of list) {
    t.prefill_tokens += m.prefill_tokens || 0; t.cached_tokens += m.cached_tokens || 0; t.prefill_s += m.prefill_s || 0; t.pmax = Math.max(t.pmax, m.prefill_tok_s_max || 0);
    t.gen_tokens += m.gen_tokens || 0; t.decode_s += m.decode_s || 0; t.gmax = Math.max(t.gmax, m.gen_tok_s_max || 0);
    t.duration_s += m.duration_s || 0;
    if (m.thinking_s != null) t.think = (t.think || 0) + m.thinking_s;
  }
  const r = (n, s) => (n > 0 && s > 0 ? n / s : 0);
  const parts = [`${list.length} turn${list.length === 1 ? '' : 's'}`, secs(t.duration_s)];
  if (t.think != null) parts.push(`Thinking ${secs(t.think)}`);
  parts.push('Prefill ' + fmtRate(r(t.prefill_tokens, t.prefill_s), t.pmax, t.prefill_tokens, `${tcount(t.prefill_tokens)} toks/ ${tcount(t.cached_tokens)} cached`));
  parts.push('Gen ' + fmtRate(r(t.gen_tokens, t.decode_s), t.gmax, t.gen_tokens, `${tcount(t.gen_tokens)} toks`));
  return parts.join(' | ');
}
// tokens per second in the best 1 s of the client's arrival times (fallback when the server sends no figures)
function windowMax(stamps, first) {
  let best = 0, j = 0;
  for (let i = 0; i < stamps.length; i++) {
    while (stamps[i] - stamps[j] >= 1) j++;
    if (stamps[i] - first >= 1) best = Math.max(best, i - j + 1);
  }
  return best;
}
// token counts in K = 1024, like the context sizes (128K = 131072): whole K when exact, else one decimal
function kfmt(n) {
  if (n < 1024) return String(n);
  const k = n / 1024;
  return (Number.isInteger(k) ? String(k) : k.toFixed(1)) + 'K';
}
function gb(b) {
  return b >= 1 << 30 ? (b / (1 << 30)).toFixed(1) + ' GB' : Math.round(b / (1 << 20)) + ' MB';
}

// ---------------------------------------------------------------- markdown (small subset)

function emph(t) {
  t = t.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>').replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
  t = t.replace(/(^|[^*\w])\*([^*\s](?:[^*\n]*[^*\s])?)\*(?![*\w])/g, '$1<em>$2</em>');
  return t.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
}
function fmtText(t) {
  t = esc(t).replace(/\u0000/g, '');
  // links are set aside while the emphasis rules run: a URL may contain * _ ~ (https://x/__init__)
  const links = [];
  t = t.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, text, url) => {
    links.push(`<a href="${url}">${emph(text)}</a>`);
    return `\u0000${links.length - 1}\u0000`;
  });
  return emph(t).replace(/\u0000(\d+)\u0000/g, (_, i) => links[+i]);
}
function inline(s) {
  let out = '', last = 0, m;
  const re = /`([^`\n]+)`/g;
  while ((m = re.exec(s))) {
    out += fmtText(s.slice(last, m.index)) + '<code>' + esc(m[1]) + '</code>';
    last = re.lastIndex;
  }
  return out + fmtText(s.slice(last));
}
const LIST = /^\s*([-*+]|\d+[.)])\s+(.*)$/;
const BLOCK_START = /^\s*(```|~~~|#{1,6}\s|>|([-*+]|\d+[.)])\s)/;
function copyWithFeedback(btn, text) {
  post({ cmd: 'copy', text });
  const orig = btn.dataset.label || btn.textContent;
  btn.dataset.label = orig;
  btn.textContent = tr('Copied', '복사됨');
  clearTimeout(btn._copyTimer);
  btn._copyTimer = setTimeout(() => { btn.textContent = orig; }, 1500);
}
function memApprox() {
  const b = S.conn && S.conn.status && S.conn.status.memory_bytes;
  if (b) return gb(b);
  return tr('about 22 GB', '약 22 GB');
}
function mdBlocks(src) {
  const lines = src.split('\n');
  const blocks = [];
  let i = 0, m;
  const row = (s) => s.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if ((m = l.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/))) {
      const fence = m[1], lang = m[2], buf = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence)) buf.push(lines[i++]);
      i++; // closing fence (absent while streaming)
      blocks.push(`<pre class="codeblock"><div class="pre-bar">${lang ? `<span class="lang">${esc(lang)}</span>` : '<span></span>'}<button type="button" class="copy-code">${tr('Copy', '복사')}</button></div><code>${esc(buf.join('\n'))}</code></pre>`);
      continue;
    }
    if (!l.trim()) { i++; continue; }
    if ((m = l.match(/^\s*(#{1,6})\s+(.*)$/))) {
      const n = Math.min(m[1].length, 4);
      blocks.push(`<h${n}>${inline(m[2])}</h${n}>`);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { blocks.push('<hr>'); i++; continue; }
    if (/^\s*>/.test(l)) {
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
      blocks.push('<blockquote>' + md(buf.join('\n')) + '</blockquote>');
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const head = row(l), rows = [];
      i += 2;
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(row(lines[i++]));
      blocks.push('<div class="table-wrap"><table><thead><tr>' + head.map((c) => `<th>${inline(c)}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map((r) => '<tr>' + r.map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>');
      continue;
    }
    if ((m = l.match(LIST))) {
      const ordered = /\d/.test(m[1]), items = [];
      const start = ordered ? parseInt(m[1], 10) : 1;
      while (i < lines.length) {
        const mm = lines[i].match(LIST);
        if (mm) { items.push(mm[2]); i++; }
        else if (items.length && lines[i].trim() && /^\s{2,}/.test(lines[i])) { items[items.length - 1] += '\n' + lines[i++].trim(); }
        else break;
      }
      const tag = ordered ? 'ol' : 'ul';
      blocks.push(`<${tag}${ordered && start !== 1 ? ` start="${start}"` : ''}>` +
        items.map((t) => '<li>' + t.split('\n').map(inline).join('<br>') + '</li>').join('') + `</${tag}>`);
      continue;
    }
    const buf = [l];
    i++;
    while (i < lines.length && lines[i].trim() && !BLOCK_START.test(lines[i])) buf.push(lines[i++]);
    blocks.push('<p>' + buf.map(inline).join('<br>') + '</p>');
  }
  return blocks;
}
function md(src) {
  return mdBlocks(src).join('');
}

// ---------------------------------------------------------------- conversation view

function atBottom() {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 60;
}
function follow(wasAtBottom) {
  if (wasAtBottom) scroller.scrollTop = scroller.scrollHeight;
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
function addUser(text) {
  const m = el('div', 'msg user');
  m.append(el('div', 'who', 'you'), el('div', 'body', text));
  logEl.append(m);
  return m;
}
function addAssistant(t) {
  t.el = el('div', 'msg assistant');
  t.body = el('div', 'abody');
  t.footEl = el('div', 'msg-foot');
  t.statsEl = el('div', 'stats');
  t.copyBtn = el('button', 'copy-msg hidden', tr('Copy', '복사'));
  t.copyBtn.type = 'button';
  t.copyBtn.title = tr('Copy answer', '답변 복사');
  t.copyBtn.onclick = () => { if (t.seg && t.seg.text) copyWithFeedback(t.copyBtn, t.seg.text); };
  t.footEl.append(t.statsEl, t.copyBtn);
  t.el.append(el('div', 'who', 'micrinf'), t.body, t.footEl);
  newSeg(t);
  logEl.append(t.el);
}
// the turn's thinking and text
function newSeg(t) {
  const g = { think: '', text: '', blocks: [], nThink: 0, mode: null, userToggled: false, t0: now() };
  g.thinkEl = el('details', 'think hidden');
  g.thinkSum = el('summary', null, tr('thinking', '생각'));
  g.thinkText = el('div', 'thinktext');
  g.thinkEl.append(g.thinkSum, g.thinkText);
  // a click shows the whole thinking (no 4-line window), or folds it again
  g.thinkSum.addEventListener('click', (e) => {
    e.preventDefault();
    g.userToggled = true;
    setThinkMode(g, g.mode === 'full' ? 'closed' : 'full');
  });
  g.thinkEl._seg = g;
  g.answerEl = el('div', 'answer');
  t.body.append(g.thinkEl, g.answerEl);
  t.seg = g;
}
function divider(text, cls) {
  const d = el('div', 'divider' + (cls ? ' ' + cls : ''), text);
  logEl.append(d);
  return d;
}

// a thinking block: 'live' = the last 4 lines while the model reasons (scrolls with it), 'closed' = only its header
// (when the reasoning ends), 'full' = all of it (a click on the header)
function setThinkMode(g, mode) {
  g.mode = mode;
  g.thinkEl.classList.toggle('live', mode === 'live');
  if (g.thinkEl.open !== (mode !== 'closed')) g.thinkEl.open = mode !== 'closed';
  g.thinkSum.title = mode === 'full' ? tr('Fold the thinking', '생각 접기') : tr('Show all of the thinking', '생각 전체 보기');
  if (mode === 'live') g.thinkText.scrollTop = g.thinkText.scrollHeight;
}
function thinkHeader(g) {
  const thinking = !g.tAnswer && !g.tEnd;
  const end = g.tAnswer || g.tEnd || now();
  return g.tFirst ? `thinking${thinking ? '…' : ''} (${(end - g.tFirst).toFixed(1)} s)` : tr('thinking', '생각');
}
function renderSeg(g) {
  if (g.think) {
    g.thinkEl.classList.remove('hidden');
    const box = g.thinkText;
    // follows the newest line unless scrolled up by hand
    const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 8;
    box.textContent = g.think;
    g.thinkSum.textContent = thinkHeader(g);
    // live while the model reasons, folded when it ends, unless clicked by hand
    const want = !g.tAnswer && !g.tEnd ? 'live' : 'closed';
    if (!g.userToggled && g.mode !== want) setThinkMode(g, want);
    else if (g.mode === 'live' && stick) box.scrollTop = box.scrollHeight;
  }
  // Keep already-finished leading blocks intact in the DOM so text selection and copy-button states survive streaming.
  if (!g.text) {
    g.blocks = [];
    g.answerEl.textContent = '';
  } else {
    const next = mdBlocks(g.text);
    const prev = g.blocks || [];
    let same = 0;
    const lim = Math.min(prev.length, next.length, g.answerEl.children.length);
    while (same < lim && prev[same] === next[same]) same++;
    while (g.answerEl.children.length > same) g.answerEl.lastElementChild.remove();
    for (let k = same; k < next.length; k++) {
      const tmp = document.createElement('div');
      tmp.innerHTML = next[k];
      if (tmp.firstElementChild) g.answerEl.append(tmp.firstElementChild);
    }
    g.blocks = next;
  }
  g.answerEl.classList.toggle('hidden', !g.text);
}
function renderTurn(t) {
  const bottom = atBottom();
  renderSeg(t.seg);
  follow(bottom);
}

// ---------------------------------------------------------------- status line

// the running turn's figures so far. Prefill: the server's prefill clock of this request (status, asked every
// 0.4 s while the prompt is read: tokens and seconds measured in the server, so no queue or poll time is in the rate);
// the last measured figures are kept, so the line keeps them while the answer streams. Decode: the client's arrival
// times.
function liveFigures(t) {
  const tn = now(), g = t.seg;
  const m = { prefill_tokens: 0, cached_tokens: 0, prefill_tok_s: 0, prefill_tok_s_max: 0, gen_tokens: t.nThink + t.nText, decode_s: 0,
    gen_tok_s: 0, gen_tok_s_max: 0, thinking_s: null };
  // this turn's request: the app's job (x-micrinf-job) once known, not another app request (e.g. the last turn's)
  const st = (S.conn && S.conn.status) || {}, list = st.active || [];
  const req = st.own_job != null ? list.find((r) => r.req_id === st.own_job) : list.find((r) => r.client === 'app');
  // the status objects are new at every poll: keep the request's latest one (same id) rather than comparing objects
  if (req) t.req = req;
  const r = t.req;
  if (r) m.cached_tokens = r.cached_tokens || 0;
  const pc = r && r.prefill;
  if (pc && pc.prefill_tok_s > 0) t.prefillLast = { tokens: pc.prefill_tokens, rate: pc.prefill_tok_s, max: pc.prefill_tok_s_max };
  if (t.prefillLast) {
    m.prefill_tokens = t.prefillLast.tokens; m.prefill_tok_s = t.prefillLast.rate; m.prefill_tok_s_max = t.prefillLast.max;
  } else if (t.tFirst && r) {
    // decoding, no measured rate (a short or cached prompt): the prompt's count with a dash, not "…"
    m.prefill_tokens = r.prefill_tokens || 0;
  }
  m.prefilling = !t.tFirst;
  if (r) m.prefill_total = r.prefill_tokens || 0;
  if (t.tFirst) {
    const last = t.stamps.length ? t.stamps[t.stamps.length - 1] : t.tFirst;
    m.decode_s = last - t.tFirst;
    m.gen_tok_s = m.decode_s > 0 ? m.gen_tokens / m.decode_s : 0;
    m.gen_tok_s_max = m.decode_s >= 1 ? Math.max(windowMax(t.stamps, t.tFirst), m.gen_tok_s) : m.gen_tok_s;
    if (t.nThink) m.thinking_s = (t.tAnswer || tn) - t.tFirst;
  }
  return m;
}
function turnLiveLine(t) {
  if (t.stopping) return `⏹ interrupted at ${secs(now() - t.t0)} · ${t.nThink + t.nText} tok — stopping…`;
  return liveStatsLine(liveFigures(t), now() - t.t0);
}
// the status bar: the running turn's line (the same text as under the reply), else the last finished one
function liveLine() {
  const t = S.busy;
  return t ? turnLiveLine(t) : S.lastDone;
}
// the finished figures: the server's (usage.micrinf), else the client's
function turnTiming(t, usage) {
  const cached = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
  if (usage && usage.micrinf) {
    return usage.micrinf.cached_tokens != null ? usage.micrinf : { ...usage.micrinf, cached_tokens: cached };
  }
  return clientFigures(t, usage);
}
function doneLine(t, usage) {
  return statsLine(turnTiming(t, usage)) + heatNote();
}
// the Mac's heat: macOS tells four levels, no temperature (and calls the second one "fair"); warm, the same work takes
// up to 1.7 times as long
const HEAT = { nominal: 'Cool', fair: 'Warm', serious: 'Hot', critical: 'Very Hot' };
function heatWord() {
  const st = S.conn && S.conn.state === 'ready' && S.conn.status;
  return (st && HEAT[String(st.thermal_state || '').toLowerCase()]) || '';
}
function heatNote() {
  const w = heatWord();
  return w && ` | Mac ${w}`;
}
function clientFigures(t, usage) {
  const n = usage && usage.completion_tokens != null ? usage.completion_tokens : t.nThink + t.nText;
  const cached = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
  const np = usage && usage.prompt_tokens != null ? usage.prompt_tokens - cached : 0;
  const pf = (t.tFirst || t.tEnd) - t.t0, dc = t.tFirst ? t.tEnd - t.tFirst : 0;
  const gen = dc > 0 ? n / dc : 0;
  return {
    prefill_tokens: np, cached_tokens: cached, prefill_s: pf, prefill_tok_s: pf > 0 ? np / pf : 0, prefill_tok_s_max: pf > 0 ? np / pf : 0,
    gen_tokens: n, decode_s: dc, gen_tok_s: gen,
    gen_tok_s_max: dc >= 1 ? Math.max(windowMax(t.stamps || [], t.tFirst), gen) : gen,
    thinking_s: t.nThink && t.tFirst ? (t.tAnswer || t.tEnd) - t.tFirst : null, duration_s: t.tEnd - t.t0,
  };
}
function serverLine() {
  const c = S.conn;
  if (!c) return '';
  if (c.state === 'ready' && c.status) {
    // (the model's folder name is not repeated here: the top bar names the model)
    // (the ready state, DFlash2 and the language mode are in the top bar, not repeated here)
    const st = c.status, bits = [];
    const max = st.max_context || 0;
    const pct = max ? Math.round((S.ctx / max) * 100) : 0;
    bits.push(`ctx ${kfmt(S.ctx)}/${kfmt(max)}` + (pct >= 50 ? ` (${pct}%)` : ''));
    if (st.memory_bytes) bits.push(gb(st.memory_bytes));
    // other clients' requests answered at the same time (this reply is slower meanwhile)
    const others = (st.active || []).filter((r) => r.client !== 'app').length;
    if (others) bits.push(tr(`${others} other request${others > 1 ? 's' : ''}`, `다른 요청 ${others}개`));
    if (st.queued) bits.push(tr(`${st.queued} waiting on server`, `서버 대기 ${st.queued}개`));
    if (st.one_at_a_time) bits.push(tr('one at a time (SSD)', '한 번에 하나씩 (SSD)'));
    return bits.join(' · ');
  }
  if (c.state === 'loading') return `◌ ${tr('loading the model', '모델 읽는 중')} · ${secs(c.elapsed || 0)}`;
  if (c.state === 'starting') return `◌ ${tr('starting the server', '서버 시작 중')} · ${secs(c.elapsed || 0)}`;
  if (c.state === 'error') return `✕ ${c.title || tr('error', '오류')}`;
  if (c.state === 'setup') return '◌ ' + tr('model folder needed', '모델 폴더 필요');
  if (c.state === 'stopped') return '○ ' + tr('server stopped', '서버 정지됨');
  if (c.state === 'stopping') return '◌ ' + tr('stopping the server…', '서버 정지 중…');
  return '◌ ' + tr('connecting…', '연결 중…');
}
// the language mode of a server whose model offers both (korean / global); null otherwise
function serverMode(st) {
  return st && st.lang_mode && (st.lang_modes || []).length > 1 ? st.lang_mode : null;
}
const MODE_ABOUT = {
  korean: ['vocabulary tuned for Korean, English and code, slightly faster', '한국어·영어·코드에 맞춘 어휘, 조금 더 빠름'],
  global: ['all languages, ~3-5 % slower', '모든 언어, 약 3-5 % 느림'],
};
function modeAbout(m) { return MODE_ABOUT[m] ? tr(MODE_ABOUT[m][0], MODE_ABOUT[m][1]) : ''; }
function pillState() {
  const c = S.conn;
  if (!c) return ['wait', tr('connecting', '연결 중')];
  if (c.state === 'ready') return S.busy || (c.status && c.status.busy) ? ['busy', tr('generating', '생성 중')] : c.status?.memory_paused ? ['ok', tr('paused', '일시 정지')] : ['ok', tr('ready', '준비됨')];
  if (c.state === 'loading') return ['wait', `${tr('loading', '로딩')} ${secs(c.elapsed || 0)}`];
  if (c.state === 'starting' || c.state === 'checking') return ['wait', tr('starting', '시작 중')];
  if (c.state === 'stopping') return ['wait', tr('stopping', '정지 중')];
  if (c.state === 'downloading') return ['wait', tr('downloading', '다운로드 중')];
  if (c.state === 'setup') return ['off', tr('no model', '모델 없음')];
  if (c.state === 'stopped') return ['off', tr('stopped', '정지됨')];
  return ['err', tr('error', '오류')];
}
function tick() {
  $('live').textContent = liveLine();
  $('server').textContent = serverLine();
  $('server').classList.toggle('warn', !!(S.conn && S.conn.state === 'ready') && ctxFrac() >= 0.9);
  const [cls, text] = pillState();
  const p = $('pill');
  p.className = 'pill ' + cls;
  p.textContent = text;
  renderSpecBadge();
  renderHeatBadge();
  renderSrv();
}
setInterval(() => {
  const t = S.busy;
  if (!t) return;
  tick();
  // in the reply's place: the figures while the prompt is read (half a second or more), nothing while it generates (the
  // status bar has them); the whole reply's line when it ends (doneLine), or the stop in progress
  const reading = !t.tFirst && now() - t.t0 >= 0.5;
  if (t.statsEl && !t.tEnd && !t.compact) t.statsEl.textContent = t.stopping || reading ? turnLiveLine(t) : '';
  const g = t.seg;
  if (g.think && !g.tAnswer && !g.tEnd) renderSegHeader(g);
}, 200);
function renderSegHeader(g) {
  g.thinkSum.textContent = thinkHeader(g);
}

// ---------------------------------------------------------------- queue

function renderQueue() {
  const q = $('queue');
  q.innerHTML = '';
  if (!S.queue.length) { q.classList.add('hidden'); return; }
  q.classList.remove('hidden');
  let head = tr(`⧗ queued (${S.queue.length})`, `⧗ 대기 중 (${S.queue.length})`);
  if (S.paused) head += tr(' · paused after an error · Enter resumes', ' · 오류 후 일시 정지 · Enter로 재개');
  else if (!S.ready) head += tr(' · sent when the model is ready', ' · 모델 준비 후 전송');
  else if (S.hold) head += tr(' · continues in a moment', ' · 잠시 후 이어서 전송');
  else head += tr(' · sent after the current reply', ' · 현재 답변 후 전송');
  const h = el('div', 'qhead', head + ' ');
  const clear = el('button', null, tr('clear', '비우기'));
  clear.onclick = () => { S.queue = []; renderQueue(); input.focus(); };
  h.append(clear);
  q.append(h);
  S.queue.slice(0, 5).forEach((text, i) => {
    const row = el('div', 'qitem');
    const x = el('button', null, '✕');
    x.title = tr('Remove from the queue', '대기열에서 제거');
    x.onclick = () => { S.queue.splice(i, 1); renderQueue(); input.focus(); };
    row.append(el('span', null, `${i + 1}.`), el('span', 'qtext', text.replace(/\s+/g, ' ')), x);
    q.append(row);
  });
  if (S.queue.length > 5) q.append(el('div', 'qitem', tr(`… +${S.queue.length - 5} more`, `… +${S.queue.length - 5}개 더`)));
}

function pump() {
  renderQueue();
  if (S.busy || !S.ready || S.paused || S.hold || S.ctxChanging || !S.queue.length) return;
  startTurn(S.queue.shift());
  renderQueue();
}

// ---------------------------------------------------------------- turns

function startTurn(text, resend) {
  const t = { id: S.nextId++, text: '', think: '', prompt: text, nThink: 0, nText: 0, t0: now(),
    stamps: [] };
  // resend: the last user message is already in the history (generated again after a larger context)
  if (!resend) {
    S.history.push({ role: 'user', content: text });
    t.userEl = addUser(text);
  }
  t.resend = !!resend;
  S.full = false;
  ctxLine();
  addAssistant(t);
  S.busy = t;
  setBusy(true);
  scroller.scrollTop = scroller.scrollHeight;
  // ctx: the server's token count after the last turn (the app compacts first when this message would pass 90 %)
  post({ cmd: 'send', id: t.id, effort: S.effort, messages: S.history, ctx: S.ctx });
  tick();
}

function setBusy(b) {
  $('send').classList.toggle('hidden', b);
  $('stop').classList.toggle('hidden', !b);
}

function stopTurn() {
  const t = S.busy;
  if (!t) {
    // a second Stop within the hold second clears the queue (like Ctrl+C twice in the TUI)
    if (S.hold) { clearTimeout(S.hold); S.hold = null; S.queue = []; renderQueue(); }
    return;
  }
  t.stopping = true;
  post({ cmd: 'stop' });
  tick();
}

function endTurn(t) {
  S.busy = null;
  setBusy(false);
  tick();
}

function onEvent(e) {
  switch (e.ev) {
    case 'settings':
      if (e.settings) setUiLang(e.settings.ui_lang || '', false);
      S.effort = e.effort || 'off';
      S.lastEffort = S.effort;
      $('effort').value = S.effort;
      S.settings = e.settings;
      if (e.levels) S.levels = e.levels;
      return;
    case 'settings_data': return showSettings(e);
    case 'settings_saved': return onSaved(e);
    case 'estimate': renderEstimate(e.estimate); return renderCtxOptions(e.plan);
    case 'ctx_changing':
      return ctxStatus(e.waiting ? tr('Changes after the current answer…', '지금 답변이 끝나면 바꿉니다…') : tr('Changing context…', '문맥 바꾸는 중…'));
    case 'ctx_changed': return onCtxChanged(e);
    case 'picked': return onPicked(e);
    case 'model_selected': return onModelSelected(e);
    case 'lang_mode_saved': return onLangModeSaved(e);
    case 'conn': return onConn(e);
    case 'open_settings':
      S.settingsSection = e.section || null;
      if ($('settings').classList.contains('hidden')) openSettings();
      else if (e.section === 'quick') $('s-quick-label').scrollIntoView({ block: 'center' });
      else if (e.section) $('s-connect-h').scrollIntoView({ block: 'start' });
      return;
    case 'download': return onDownload(e);
    case 'update':
      if (e.show) S.updateHidden = null;
      return renderUpdate(e.update);
    case 'connect': return renderConnect(e.snippets);
    case 'hotkey_failed':
      return notice(tr(
        `⚠ The quick panel shortcut ${e.shortcut} could not be registered. Another app may be using it: choose other keys in Settings.`,
        `⚠ 빠른 실행 단축키 ${e.shortcut} 등록에 실패했습니다. 다른 앱이 쓰고 있을 수 있으니 설정에서 다른 키를 고르세요.`));
    case 'connect_status': return renderConnectStatus(e);
    case 'confirm_quit':
      $('q-title').textContent = tr('Stop the model server?', '모델 서버를 정지할까요?');
      $('q-text').textContent = tr(
        `Micrinf started the model server. Stopping it unloads the model and frees ${memApprox()} of memory. Keep it running if you also use the API (Claude Code, other apps) or want the next start to be instant.`,
        `Micrinf가 모델 서버를 시작했습니다. 정지하면 모델을 내려 ${memApprox()} 메모리를 확보합니다. API(Claude Code·Zed 등)를 함께 쓰거나 다음 시작을 바로 하려면 계속 실행해 두세요.`);
      $('modal').querySelectorAll('.dialog-buttons button').forEach((b) => { b.disabled = false; });
      $('modal').classList.remove('hidden');
      $('q-stop').focus();
      return;
    case 'stopping':
      $('modal').classList.remove('hidden');
      $('q-title').textContent = tr('Stopping the server…', '서버를 정지하는 중…');
      $('modal').querySelectorAll('.dialog-buttons button').forEach((b) => { b.disabled = true; });
      return;
    case 'chats': return renderHistory(e);
    case 'chat': return e.error ? notice('⚠ ' + e.error) : restoreChat(e.chat);
    case 'chat_saved':
      if (e.error) notice('⚠ ' + tr('The chat was not saved: ', '대화를 저장하지 못했습니다: ') + e.error);
      else if (e.id === S.chatId) { S.chatCreated = e.created; S.chatTitle = e.title; }
      return;
  }
  const t = S.busy;
  if (!t || e.id !== t.id) return; // a turn that was dropped (New chat)
  const g = t.seg;
  switch (e.ev) {
    case 'think':
      if (t.tFirst) t.stamps.push(now());
      if (!t.tFirst) t.tFirst = now();
      if (!g.tFirst) g.tFirst = now();
      g.think += e.t;
      g.nThink++;
      t.nThink++;
      t.dirty = true;
      break;
    case 'text':
      if (t.tFirst) t.stamps.push(now());
      if (!t.tFirst) t.tFirst = now();
      if (!t.tAnswer) t.tAnswer = now();
      if (!g.tFirst) g.tFirst = now();
      if (!g.tAnswer) g.tAnswer = now();
      g.text += e.t;
      g.nText = (g.nText || 0) + 1;
      t.nText++;
      t.text += e.t;
      t.dirty = true;
      break;
    case 'done': {
      t.tEnd = now();
      if (!g.tEnd) g.tEnd = now();
      if (e.usage && e.usage.prompt_tokens != null) S.ctx = e.usage.prompt_tokens + (e.usage.completion_tokens || 0);
      for (const m of e.messages || []) S.history.push(m);
      S.lastAsstEl = t.el;
      renderTurn(t);
      if (t.copyBtn && t.seg.text && !t.compact) t.copyBtn.classList.remove('hidden');
      if (e.cancelled) {
        t.statsEl.textContent = `⏹ interrupted at ${secs(t.tEnd - t.t0)} · ${t.nThink + t.nText} tok`;
        S.lastDone = t.statsEl.textContent;
        noteLast({ stats: t.statsEl.textContent, finish: 'cancelled' });
        saveChat();
        endTurn(t);
        if (S.queue.length) {
          S.hold = setTimeout(() => { S.hold = null; pump(); }, 1000);
          renderQueue();
        }
      } else {
        let line = doneLine(t, e.usage);
        const full = e.finish === 'length' && contextFull(e.usage);
        if (full) line += ' · ' + tr('the context is full', '문맥이 가득 찼습니다');
        else if (e.finish === 'length') line += ' · stopped at the token limit';
        t.statsEl.textContent = line;
        S.lastDone = line;
        noteLast({ stats: line, finish: e.finish || null, timing: turnTiming(t, e.usage) });
        if (full) noteLast({ full: true });
        saveChat();
        const mi = e.usage && e.usage.micrinf;
        if (mi && mi.gen_tok_s > 0) post({ cmd: 'last_reply', rate: `${mi.gen_tok_s.toFixed(1)} tok/s` });
        else {
          const n = e.usage && e.usage.completion_tokens != null ? e.usage.completion_tokens : t.seg.nThink + (t.seg.nText || 0);
          const g = t.seg;
          if (g.tFirst && g.tEnd > g.tFirst) post({ cmd: 'last_reply', rate: rate(n, g.tEnd - g.tFirst) });
        }
        endTurn(t);
        S.notice = !!e.ctx_notice || full;
        if (full && !autoCompact()) {
          if (S.queue.length) S.paused = true; // the next message would not fit either
          S.full = true;
        }
        ctxLine();
        pump();
      }
      return;
    }
    case 'auto_compact':
      // the message would take the conversation over 90 %: summarize first, then send it into the continued chat
      S.history.pop();
      if (t.userEl) t.userEl.remove();
      t.el.remove();
      S.pending = t.prompt;
      endTurn(t);
      startCompact(true);
      return;
    case 'error': {
      t.tEnd = now();
      const tooLong = e.refused && /too long|maximum context length/i.test(e.msg || '');
      let compactNow = false;
      if (tooLong) {
        // the message does not fit: it waits for Compact or a larger context (one line offers both), or is sent
        // after an automatic compaction
        if (!t.resend) { S.history.pop(); t.userEl.remove(); S.pending = t.prompt; }
        t.el.remove();
        compactNow = autoCompact() && canCompact();
        S.full = !compactNow;
      } else if (e.refused) {
        // refused (server gone, ...): the message goes back into the input box
        if (!t.resend) {
          S.history.pop();
          t.userEl.remove();
          if (!input.value.trim()) { input.value = t.prompt; autosize(); } else S.queue.unshift(t.prompt);
        }
        t.el.remove();
        divider('⚠ ' + e.msg, 'stats err');
      } else {
        for (const m of e.messages || []) S.history.push(m);
        S.lastAsstEl = t.el;
        renderTurn(t);
        t.statsEl.textContent = '⚠ ' + e.msg;
        t.statsEl.classList.add('err');
        noteLast({ stats: t.statsEl.textContent, finish: 'error' });
        saveChat();
      }
      S.lastDone = '⚠ ' + e.msg;
      if (S.queue.length && !compactNow) S.paused = true;
      endTurn(t);
      renderQueue();
      ctxLine();
      scroller.scrollTop = scroller.scrollHeight;
      if (compactNow) startCompact(true);
      return;
    }
    case 'compact_note':
      t.statsEl.textContent = tr(`The conversation (${kfmt(e.tokens)} tokens) is shortened to fit the summary request…`,
        `요약 요청에 맞게 대화(${kfmt(e.tokens)} 토큰)를 줄이는 중…`);
      return;
    case 'compacted': return onCompacted(t, e);
    default:
      return;
  }
}

window.micrinf = (events) => {
  for (const e of events) {
    try { onEvent(e); } catch (err) { post({ cmd: 'log', text: String(err && err.stack || err) }); }
  }
  const t = S.busy;
  if (t && t.dirty) { t.dirty = false; renderTurn(t); }
  tick();
};

// ---------------------------------------------------------------- connection panel

function panel(title, text, log, buttons, progress) {
  const p = $('panel');
  const pr = $('panel-progress');
  if (progress) {
    pr.classList.remove('hidden');
    $('panel-bar').style.width = `${Math.min(100, progress.frac * 100).toFixed(1)}%`;
    $('panel-ptext').textContent = progress.text;
  } else pr.classList.add('hidden');
  p.classList.remove('hidden');
  $('panel-models').classList.add('hidden'); // the first run's model choice shows it again
  $('panel-title').textContent = title;
  $('panel-text').textContent = text || '';
  const lg = $('panel-log');
  if (log && log.length) { lg.textContent = log.join('\n'); lg.classList.remove('hidden'); lg.scrollTop = lg.scrollHeight; }
  else lg.classList.add('hidden');
  const b = $('panel-buttons');
  const sig = (buttons || []).map((x) => x[0]).join('|');
  if (b.dataset.sig !== sig) {
    b.dataset.sig = sig;
    b.innerHTML = '';
    for (const [label, fn, cls] of buttons || []) {
      const bt = el('button', cls || null, label);
      bt.onclick = fn;
      b.append(bt);
    }
  }
}
const BTN_LOG = () => [tr('Open server log', '서버 로그 열기'), () => post({ cmd: 'open_log' })];
const BTN_PICK = () => [tr('Choose model folder…', '모델 폴더 선택…'), () => post({ cmd: 'pick_model' })];
const BTN_RETRY = () => [tr('Retry', '다시 시도'), () => post({ cmd: 'retry' }), 'primary'];

function onConn(c) {
  S.conn = c;
  if (!$('settings').classList.contains('hidden')) { renderStats(); renderSpecNow(); }
  const wasReady = S.ready;
  S.ready = c.state === 'ready';
  if (c.status && c.status.model_id) {
    // model · bits · language mode (korean / global, for a model with both output heads)
    const mode = serverMode(c.status);
    $('model').textContent = c.status.model_id + (c.model_label ? ' · ' + c.model_label : '') +
      (mode ? ' · ' + mode : '') + (c.status.engine === 'fake' ? ' · fake engine' : '');
  }
  switch (c.state) {
    case 'ready':
      if (!dlPanel()) $('panel').classList.add('hidden');
      if (!wasReady) {
        if (!logEl.children.length) divider(tr('Ready. Ask anything — 한국어로도 물어보세요.', '준비되었습니다. 무엇이든 물어보세요.'));
        if (S.resend) resendAfterRestart(c.status || {});
        pump();
        input.focus();
      }
      break;
    case 'checking':
      panel(tr('Connecting…', '연결 중…'), c.text, null, []);
      break;
    case 'setup':
      if (c.models) S.setup = c;
      if (!S.dl || S.dl.state !== 'running') setupPanel();
      break;
    case 'downloading':
      break;
    case 'starting':
      panel(tr('Starting the server', '서버 시작 중'), `${tr('model', '모델')} ${c.model || ''}${c.note ? '\n' + c.note : ''}\n${secs(c.elapsed || 0)}`, c.log, [BTN_LOG()]);
      break;
    case 'loading':
      if (dlPanel()) break;
      if (c.status && c.status.making_room) {
        const r = c.status.making_room;
        panel(tr('Making room in memory', '메모리 확보 중'),
          tr(`Waiting for other apps to leave memory: ${gb(r.done)} of ${gb(r.total)}.`, `다른 앱이 쓰던 메모리를 비우고 있습니다: ${gb(r.done)} / ${gb(r.total)}`)
            + usersLine(c.memory_users) + `\n${secs(c.elapsed || 0)}`, c.log, [BTN_LOG()]);
        break;
      }
      panel(tr('Loading the model', '모델 읽는 중'),
        tr(`About ${memApprox().replace(/^about /i, '')} is read into memory; the first start also builds a small cache.\n${secs(c.elapsed || 0)}`,
          `${memApprox()}를 메모리로 읽고 있습니다. 처음 실행할 때는 작은 캐시도 함께 만듭니다.\n${secs(c.elapsed || 0)}`),
        c.log, [BTN_LOG()]);
      break;
    case 'stopping':
      panel(tr('Stopping the server…', '서버를 정지하는 중…'), tr('The model is being unloaded.', '모델을 메모리에서 내리고 있습니다.'), null, []);
      break;
    case 'stopped':
      panel(tr('The server is stopped', '서버가 정지되었습니다'),
        tr('The model is unloaded. Start it again here or from the Micrinf menu bar item.', '모델을 내렸습니다. 여기나 메뉴 막대의 Micrinf 아이콘에서 다시 시작할 수 있습니다.'), null,
        [[tr('Start server', '서버 시작'), () => post({ cmd: 'start_server' }), 'primary'], BTN_LOG()]);
      break;
    case 'error':
      if (/Insufficient Memory/.test(c.text || '')) {
        panel(tr('Not enough memory for the model', '모델을 올릴 메모리가 부족합니다'),
          tr('Other apps hold too much memory. Close some and try again.', '다른 앱이 메모리를 많이 쓰고 있습니다. 몇 개를 닫고 다시 시도해 주세요.') + usersLine(c.memory_users), c.log, [BTN_RETRY(), BTN_LOG()]);
        break;
      }
      panel(c.title || tr('Error', '오류'), c.text, c.log, c.can_pick ? [BTN_RETRY(), BTN_PICK(), BTN_LOG()] : [BTN_RETRY(), BTN_LOG()]);
      scroller.scrollTop = scroller.scrollHeight;
      break;
  }
  renderQueue();
}

// "\nUsing the most: Chrome 6.1 GB, …"
function usersLine(list) {
  if (!list || !list.length) return '';
  const names = list.map(([n, b]) => `${n} ${gb(b)}`).join(', ');
  return '\n' + tr(`Using the most: ${names}. Closing them helps.`, `많이 쓰는 앱: ${names}. 닫으면 빨라집니다.`);
}

// ---------------------------------------------------------------- dialogs

let confirmCancel = null;
function closeConfirm(runCancel) {
  if ($('confirm').classList.contains('hidden')) return;
  $('confirm').classList.add('hidden');
  const fn = runCancel ? confirmCancel : null;
  confirmCancel = null;
  if (fn) fn();
}
function confirmBox(title, text, buttons) {
  $('c-title').textContent = title;
  $('c-text').textContent = text;
  const b = $('c-buttons');
  b.innerHTML = '';
  confirmCancel = buttons && buttons.length ? (buttons[0][1] || null) : null;
  let focusBtn = null;
  for (const [label, fn, cls] of buttons) {
    const bt = el('button', cls || null, label);
    bt.onclick = () => { closeConfirm(false); if (fn) fn(); };
    b.append(bt);
    if (!focusBtn || cls === 'primary') focusBtn = bt;
  }
  $('confirm').classList.remove('hidden');
  if (focusBtn) focusBtn.focus();
}

// ---------------------------------------------------------------- settings page

const FIELD_LABEL = {
  models_dir: ['models folder', '모델 폴더'], model_dir: ['model', '모델'], max_context: ['context size', '문맥 크기'],
  idle_unlock_minutes: ["idle timeout", "유휴 시간"], kv_cache: ['KV cache', 'KV 캐시'], lang_mode: ['language mode', '언어 모드'], speculate: ['speculative decoding', '추측 디코딩'],
  port: ['port', '포트'], api_key: ['API key', 'API 키'], max_concurrency: ['requests at once', '동시 요청'],
  kv_tier: ['beyond memory (SSD)', '메모리 초과 (SSD)'],
  on_quit: ['when quitting', '앱 종료 시'], menubar_with_cli: ['menu bar', '메뉴 막대'], quick_shortcut: ['quick panel', '빠른 실행'], quick_actions: ['quick panel buttons', '빠른 실행 버튼'], check_updates: ['updates', '업데이트'],
  effort: ['default effort', '기본 추론 강도'], max_tokens: ['max reply tokens', '최대 답변 토큰'], auto_compact: ['auto-summarize', '자동 요약'],
  'sampling.mode': ['generation', '생성 방식'], 'sampling.force_greedy': ['API greedy override', '외부 API 그리디 강제'], 'sampling.temperature': ['temperature', 'temperature'], 'sampling.top_p': ['top_p', 'top_p'],
  'sampling.top_k': ['top_k', 'top_k'], 'sampling.presence_penalty': ['presence_penalty', 'presence_penalty'],
};
function fieldLabel(f) { return FIELD_LABEL[f] ? tr(FIELD_LABEL[f][0], FIELD_LABEL[f][1]) : f; }
const SET = { data: null, saved: null, plan: null };

function openSettings() {
  post({ cmd: 'get_settings' });
}
function closeSettings() {
  $('settings').classList.add('hidden');
  input.focus();
}
// Esc, Close, ⌘,: with edits not saved yet, ask first (save / discard / keep editing)
function requestCloseSettings() {
  const f = changedFields();
  if (!f.length) return closeSettings();
  const n = f.length;
  confirmBox(tr('Unsaved changes', '저장하지 않은 변경'),
    tr(`${n} setting${n > 1 ? 's' : ''} changed: ${f.map(fieldLabel).join(', ')}.\nSave before closing?`,
      `변경한 설정 ${n}개: ${f.map(fieldLabel).join(', ')}.\n닫기 전에 저장할까요?`), [
      [tr('Keep editing', '계속 편집')],
      [tr('Discard', '버리고 닫기'), () => closeSettings()],
      [tr('Save', '저장'), saveSettings, 'primary'],
    ]);
}
// back to the saved values (the form is filled again)
function revertSettings() {
  if (!SET.data) return;
  rerenderSettings(true);
  setMsg('', false);
}
// A hint is one line; the rest (`long`, HTML of our own) opens under "more".
function setHint(id, short, long) {
  const h = $(id);
  h.textContent = '';
  h.append(el('span', null, short));
  if (!long) return;
  const more = el('div', 'more hidden');
  more.innerHTML = long;
  const b = el('button', 'link', tr('more', '자세히'));
  b.type = 'button';
  b.onclick = () => { const hid = more.classList.toggle('hidden'); b.textContent = hid ? tr('more', '자세히') : tr('less', '접기'); };
  h.append(b, more);
}
function showSettings(d) {
  SET.data = d;
  SET.saved = d.settings;
  const s = d.settings;
  $('s-modelsdir-label').textContent = tr('Models folder', '모델 폴더');
  $('s-modelsdir').value = s.models_dir || d.models_dir_effective || '';
  $('s-modelsdir').placeholder = d.models_dir_default || '~/.micrinf/models';
  $('s-modelsdir-pick').textContent = tr('Choose…', '선택…');
  setHint('s-modelsdir-hint', tr('Where the models are; downloads go here.', '모델이 있는 폴더 (다운로드도 여기에 저장).'),
    tr('The table below lists the models in it. A model folder in it may be a link (symlink) to the files elsewhere.',
      '아래 표는 이 폴더의 모델을 보여 줍니다. 그 안의 모델 폴더는 다른 곳의 파일을 가리키는 링크(심볼릭 링크)여도 됩니다.'));
  $('s-models-label').textContent = tr('Model', '모델');
  renderModels($('s-models'), d.models, { onPick: chooseModel });
  $('s-ctx-label').textContent = tr('Context size', '문맥 크기');
  if (!S.ctxChanging) ctxStatus('');
  renderCtxOptions(d.plan, 'open');
  $('s-idle-label').textContent = tr('Release memory locks when idle', '유휴 시 메모리 잠금 해제');
  $('s-idle-hint').textContent = tr('The next request resumes automatically. It may take longer if macOS swapped out memory.', '다음 요청에 자동으로 복귀합니다. 메모리가 스왑되면 첫 응답이 늦어질 수 있습니다.');
  const minutes = s.idle_unlock_minutes ?? 10;
  $('s-idle').replaceChildren(...[...new Set([0,5,10,30,60,minutes])].map(n => new Option(n ? tr(n+' min', n+'분') : tr('Never','사용 안 함'), String(n))));
  $('s-idle').value = String(minutes);
  $('s-kv').value = s.kv_cache;
  renderModeRow(s.lang_mode, d.model_modes);
  renderSpecRow(s.speculate);
  $('s-conc').value = String(s.max_concurrency || 4);
  $('s-conc-label').textContent = tr('Requests at once', '동시 요청');
  setHint('s-conc-hint', tr('Answered at the same time, up to this many; the rest wait.', '이 개수까지 동시에 답하고 나머지는 기다립니다.'),
    tr('The app, Claude Code and Zed share the model. This app\'s chat goes first, and each answer is slower while several run. 1: one at a time.',
      '앱·Claude Code·Zed가 모델을 함께 씁니다. 이 앱의 채팅이 먼저이며, 여러 개가 함께 돌면 각 답변은 느려집니다. 1: 한 번에 하나씩.'));
  $('s-tier').checked = !!s.kv_tier;
  $('s-tier-label').textContent = tr('Beyond memory (SSD)', '메모리 초과 (SSD)');
  $('s-tier-text').textContent = tr('Contexts larger than memory, with the KV on the SSD (experimental)', '메모리보다 큰 문맥: KV를 SSD에 둠 (실험적)');
  setHint('s-tier-hint', tr('For sizes that do not fit in memory (512K, 1M, custom). Experimental, off by default.', '메모리에 안 맞는 크기(512K, 1M, 직접 입력)용. 실험적, 기본은 꺼짐.'),
    tr('Other requests still run side by side; a conversation that is beyond memory runs alone (the others wait for it) and keeps up to ~5.7 GB (512K) or ~11 GB (1M) on the SSD, deleted when it ends; reading a full 512K prompt takes ~20 minutes (1M: ~50), then answers come at ~20 tokens/s and follow-up questions start within seconds. Each answer token looks at the parts of the document held in memory (about half at 512K), so results can differ slightly from a Mac with enough memory. Off by default.',
      '다른 요청은 그대로 함께 처리되고, 메모리를 넘는 대화는 혼자 처리되며(다른 요청은 기다림) SSD에 최대 약 5.7 GB(512K)·11 GB(1M)를 쓰며 대화가 끝나면 지웁니다. 512K 프롬프트를 처음 읽는 데 약 20분(1M: 약 50분)이 걸리고, 그 뒤 답변은 약 20 tok/s, 이어지는 질문은 몇 초 안에 시작합니다. 답변은 메모리에 있는 문서 부분(512K에서 약 절반)을 보고 만들므로 메모리가 충분한 Mac과 결과가 조금 다를 수 있습니다. 기본은 꺼짐.'));
  $('s-port').value = s.port;
  $('s-key').value = s.api_key || '';
  $('s-quit').value = s.on_quit;
  $('s-menubar').checked = s.menubar_with_cli !== false;
  fillShortcut(s.quick_shortcut);
  fillActions(s.quick_actions);
  $('s-port-hint').textContent = d.server_port ? tr(`The running server listens on port ${d.server_port}. Default 8484.`, `실행 중인 서버의 포트: ${d.server_port} (기본 8484)`) : tr('Default 8484.', '기본 8484');
  $('s-effort').value = s.effort;
  setHint('s-effort-hint', tr('off: fastest · high / xhigh: more accurate for hard questions · max: no limit.', 'off: 가장 빠름 · high / xhigh: 어려운 질문에 더 정확 · max: 제한 없음.'),
    tr('In brackets: the most thinking tokens (max may use the rest of the context). The first chat starts with this; later chats keep the effort chosen last under the message box.',
      '괄호 안은 최대 생각 토큰 수입니다 (max는 남은 문맥을 다 쓸 수 있음). 첫 대화는 이 값으로 시작하고, 이후 대화는 입력창 아래에서 마지막으로 고른 값을 유지합니다.'));
  setHint('s-quit-hint', tr('Only for a server the app started; one started elsewhere is always left running.', '이 앱이 시작한 서버에만 적용됩니다. 밖에서 시작한 서버는 항상 그대로 둡니다.'));
  setHint('s-menubar-hint', tr('The app then runs as a menu bar item only, and quits a few seconds after the server stops.', '이 경우 메뉴 막대 아이콘으로만 실행되며, 서버가 꺼지면 몇 초 뒤 종료됩니다.'),
    tr('No window, no Dock icon. <code>micrinf start --no-menubar</code> skips it once.', '창과 Dock 아이콘이 없습니다. <code>micrinf start --no-menubar</code>로 한 번 건너뛸 수 있습니다.'));
  setHint('s-quick-hint', tr('Select text in any app and press the keys: translate, explain, rewrite or check grammar.', '어느 앱에서든 글을 선택하고 누르면 번역·설명·재작성·문법 검사를 합니다.'),
    tr('Click the keys to change them; they need ⌘, ⌃ or ⌥, or a function key. Reading the selection needs the Accessibility permission.',
      '키를 클릭하면 바꿀 수 있습니다. ⌘, ⌃, ⌥ 중 하나나 기능 키가 필요합니다. 선택한 글을 읽으려면 손쉬운 사용 권한이 필요합니다.'));
  setHint('s-updates-hint', tr('One request a day to api.github.com (the version only); nothing is installed.', '하루 한 번 api.github.com에 버전 정보만 보냅니다. 설치는 하지 않습니다.'),
    tr('A notice shows how to upgrade. <code>MICRINF_NO_UPDATE_CHECK=1</code> also turns it off.', '새 버전이 있으면 업그레이드 방법을 알려 줍니다. <code>MICRINF_NO_UPDATE_CHECK=1</code>로도 끌 수 있습니다.'));
  $('s-samp').value = s.sampling.mode;
  $('s-force').checked = !!s.sampling.force_greedy;
  $('s-temp').value = s.sampling.temperature;
  $('s-topp').value = s.sampling.top_p;
  $('s-topk').value = s.sampling.top_k;
  $('s-pp').value = s.sampling.presence_penalty;
  $('s-maxtok').value = s.max_tokens;
  $('s-auto').checked = s.auto_compact !== false;
  $('s-updates').checked = s.check_updates !== false;
  $('s-auto-label').textContent = tr('Auto-summarize (90%)', '자동 요약 (90%)');
  $('s-auto-text').textContent = tr('when a message would take the chat over 90% of the context, summarize it first and continue from the summary (the original stays in History)',
    '메시지를 보내면 문맥이 90%를 넘을 때, 먼저 대화를 요약하고 요약에서 이어갑니다 (원래 대화는 기록에 남음)');
  clearErrors();
  SET.base = buildSettings().s; // the form as filled from the saved settings: "changed" is measured against it
  settingsChanged();
  renderEstimate(d.estimate);
  requestEstimate(); // the running server's own figures for the context sizes
  const pending = (d.restart_pending || []).map(fieldLabel);
  setMsg(pending.length ? tr(`The running server differs from: ${pending.join(', ')}. Save to restart it with these settings.`,
    `실행 중인 서버와 다른 항목: ${pending.join(', ')}. 저장하면 이 설정으로 다시 시작합니다.`) : '', false);
  renderConnect(d.connect);
  renderStats();
  $('s-about').textContent = tr('Qwen4 35B-A3B on this Mac · text only: images, photos and files are not supported.',
    'Qwen4 35B-A3B (이 Mac에서 실행) · 텍스트 전용: 이미지·사진·파일은 지원하지 않습니다.');
  $('s-adv-sum').textContent = tr('KV cache · requests at once · SSD · port · API key · sampling', 'KV 캐시 · 동시 요청 · SSD · 포트 · API 키 · 샘플링');
  $('settings').classList.remove('hidden');
  applySearch();
  if (S.settingsSection === 'connect') { S.settingsSection = null; $('sec-connect').scrollIntoView({ block: 'start' }); }
  else if (S.settingsSection === 'quick') { S.settingsSection = null; $('s-quick-label').scrollIntoView({ block: 'center' }); }
  else if (S.settingsSection === 'context') {
    S.settingsSection = null;
    const row = $('s-ctx-row');
    row.scrollIntoView({ block: 'center' });
    row.classList.add('flash');
    setTimeout(() => row.classList.remove('flash'), 1500);
  } else document.querySelector('.set-inner').scrollTop = 0;
}
// the requests the server is answering (status.active, from the app: daemon::Request)
const REQ_CLIENT = { app: ['this app', '이 앱'], 'claude-code': ['Claude Code', 'Claude Code'], zed: ['Zed', 'Zed'],
  terminal: ['terminal', '터미널'], other: ['other', '기타'] };
const REQ_STATE = { prefill: ['reading the prompt', '프롬프트 읽는 중'], decode: ['answering', '답변 중'],
  waiting: ['waiting for memory', '메모리 대기 중'] };
const REQ_PRIO = { interactive: ['interactive', '대화형'], main: ['main', '기본'], side: ['side', '보조'] };
const THERMAL = { nominal: ['normal', '정상'], fair: ['warm', '약간 높음'], serious: ['hot', '높음'], critical: ['very hot', '매우 높음'] };
// "Current status" (from /engine/v1/status, polled every 2 s while ready): memory, context use as a bar, thermal
// state, the last answer's figures, and the requests being answered as a small table
function renderStats() {
  const c = S.conn, st = c && c.state === 'ready' && c.status;
  const box = $('s-stats');
  box.textContent = '';
  if (!st) return;
  const n = (x) => Math.round(x || 0).toLocaleString('en-US');
  const pick = (m, k) => (m[k] ? tr(m[k][0], m[k][1]) : k);
  box.append(el('div', 'card-title', tr('Current status', '현재 상태')));
  const grid = el('div', 'stat-grid');
  const add = (k, v) => { grid.append(el('span', 'k', k)); const d = el('span', 'v'); if (v instanceof Node) d.append(v); else d.textContent = v; grid.append(d); return d; };
  if (st.memory_bytes) add(tr('Memory', '메모리'), gb(st.memory_bytes) + (st.resident_bytes ? tr(` (resident ${gb(st.resident_bytes)})`, ` (상주 ${gb(st.resident_bytes)})`) : ''));
  if (st.thermal_state) {
    const t = el('span', 'thermal ' + String(st.thermal_state).toLowerCase(), pick(THERMAL, String(st.thermal_state).toLowerCase()));
    t.title = st.thermal_state;
    add(tr('Thermal state', '발열 상태'), t);
  }
  if (st.max_context) {
    const live = st.live_tokens || 0, pct = Math.min(100, Math.round((live / st.max_context) * 100));
    const bar = el('div', 'ctxbar');
    const fill = el('div', pct >= 90 ? 'fill hot' : pct >= 70 ? 'fill warm' : 'fill');
    fill.style.width = Math.max(pct, live ? 1 : 0) + '%';
    bar.append(fill);
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-valuenow', String(pct));
    const v = el('span', 'ctxuse');
    v.append(bar, el('span', null, `${kfmt(live)} / ${kfmt(st.max_context)} (${pct}%)`));
    add(tr('Context in use', '문맥 사용량'), v);
  }
  const l = st.last;
  if (l && l.timing) {
    const lt = l.timing.cached_tokens != null ? l.timing : { ...l.timing, cached_tokens: l.reused_tokens || 0 };
    add(tr('Last answer', '마지막 답변'), statsLine(lt));
  } else if (l) {
    add(tr('Last answer', '마지막 답변'), `${n(l.gen_tokens)} tok at ${(l.decode_tok_s || 0).toFixed(1)} tok/s · prefill ${n(l.prefill_tokens)} tok at ${n(l.prefill_tok_s)} tok/s · ${n(l.reused_tokens)} reused from cache`);
  }
  // this chat's turns (the figures saved with each reply)
  const turns = S.history.filter((m) => m.role === 'assistant' && m.timing).map((m) => m.timing);
  if (turns.length) add(tr('This chat', '이 대화'), totalsLine(turns));
  box.append(grid);
  // a conversation beyond memory (SSD) makes the requests run one at a time for now
  const one = st.one_at_a_time;
  if (one) {
    box.append(el('div', 'reqs-head', one.state === 'waiting'
      ? tr('One at a time: a conversation beyond memory (SSD) waits for the running requests to end, then runs alone.',
        '한 번에 하나씩: 메모리를 넘는(SSD) 대화가 처리 중인 요청이 끝나기를 기다린 뒤 혼자 처리됩니다.')
      : tr('One at a time: a conversation beyond memory (SSD) is running; other requests wait until it ends.',
        '한 번에 하나씩: 메모리를 넘는(SSD) 대화가 처리 중이라 다른 요청은 끝날 때까지 기다립니다.')));
  }
  const reqs = st.active || [];
  const slots = (st.sequences || []).length;
  let head = tr('Requests in flight', '처리 중인 요청') + ' ' + (slots ? `${reqs.length}/${slots}` : String(reqs.length));
  if (st.queued) head += tr(` · ${st.queued} waiting`, ` · ${st.queued}개 대기`);
  box.append(el('div', 'reqs-head', head));
  if (!reqs.length) { box.append(el('div', 'dim small', tr('None right now.', '지금은 없습니다.'))); return; }
  const tb = el('table', 'reqs');
  const hr = el('tr');
  for (const h of [tr('Client', '클라이언트'), tr('State', '상태'), tr('Progress', '진행'), tr('Speed', '속도'), tr('Priority', '우선순위')]) hr.append(el('th', null, h));
  const th = el('thead');
  th.append(hr);
  tb.append(th);
  const body = el('tbody');
  for (const r of reqs) {
    const tr_ = el('tr');
    const prog = r.state === 'prefill' && r.prompt_tokens ? `${Math.floor((r.read_tokens / r.prompt_tokens) * 100)}% / ${kfmt(r.prompt_tokens)}`
      : r.state === 'decode' ? `${r.gen_tokens} tok` : '–';
    const speed = r.state === 'decode' && r.tok_s != null ? `${r.tok_s.toFixed(1)} tok/s` : '–';
    for (const t of [pick(REQ_CLIENT, r.client), pick(REQ_STATE, r.state), prog, speed, r.priority ? pick(REQ_PRIO, r.priority) : '–']) tr_.append(el('td', null, t));
    body.append(tr_);
  }
  tb.append(body);
  box.append(tb);
}
function num(id) {
  const v = $(id).value.trim();
  return v === '' ? NaN : Number(v);
}
// the settings object from the form; null (and the fields marked) when a number does not parse
function buildSettings() {
  const s = JSON.parse(JSON.stringify(SET.saved));
  const bad = [];
  const n = (id, field, int) => {
    const v = num(id);
    if (!Number.isFinite(v) || (int && !Number.isInteger(v)) || v < 0) { bad.push([field, int ? 'a whole number' : 'a number']); return 0; }
    return v;
  };
  s.models_dir = $('s-modelsdir').value.trim() || null;
  // max_context is not part of the form: a choice applies at once (setContext)
  s.idle_unlock_minutes = Number($('s-idle').value);
  s.kv_cache = $('s-kv').value;
  // disabled: the model has one head; the saved choice stays for a model with both
  if (!$('s-mode').disabled) s.lang_mode = $('s-mode').value;
  s.speculate = $('s-spec').value;
  s.max_concurrency = Number($('s-conc').value);
  s.kv_tier = $('s-tier').checked;
  s.port = n('s-port', 'port', true);
  s.api_key = $('s-key').value.trim();
  s.on_quit = $('s-quit').value;
  s.menubar_with_cli = $('s-menubar').checked;
  s.quick_shortcut = $('s-quick').checked ? SHORTCUT.value : '';
  s.quick_actions = readActions();
  s.effort = $('s-effort').value;
  s.sampling.mode = $('s-samp').value || 'auto';
  s.sampling.force_greedy = s.sampling.mode === 'greedy' && $('s-force').checked;
  if (s.sampling.mode === 'manual') {
    s.sampling.temperature = n('s-temp', 'sampling.temperature', false);
    s.sampling.top_p = n('s-topp', 'sampling.top_p', false);
    s.sampling.top_k = n('s-topk', 'sampling.top_k', true);
    s.sampling.presence_penalty = n('s-pp', 'sampling.presence_penalty', false);
  }
  s.max_tokens = n('s-maxtok', 'max_tokens', true);
  s.auto_compact = $('s-auto').checked;
  s.check_updates = $('s-updates').checked;
  if (s.port > 65535) bad.push(['port', 'between 1024 and 65535']);
  return { s, bad };
}
function clearErrors() {
  document.querySelectorAll('#settings .err').forEach((e) => e.remove());
  document.querySelectorAll('#settings .bad').forEach((e) => e.classList.remove('bad'));
}
function showErrors(errors) {
  clearErrors();
  for (const [field, msg] of errors) {
    const box = document.querySelector(`#settings [data-field="${field}"]`);
    if (!box) continue;
    box.classList.add('bad');
    const adv = box.closest('details');
    if (adv) adv.open = true;
    const row = box.classList.contains('row') ? box : box.closest('.row');
    const e = el('div', 'err', (box === row ? '' : field.replace('sampling.', '') + ': ') + msg);
    row.append(e);
  }
  const first = document.querySelector('#settings .bad');
  if (first) first.scrollIntoView({ block: 'center' });
}
function setMsg(text, err) {
  $('s-msg').textContent = text;
  $('s-msg').classList.toggle('err', !!err);
}
// the fields whose form value differs from the form as it was filled (the context size and the model apply at once
// and are not form fields)
function getPath(o, f) { return f.split('.').reduce((a, k) => (a == null ? undefined : a[k]), o); }
function changedFields() {
  if (!SET.base) return [];
  const { s } = buildSettings();
  const out = [], seen = new Set();
  document.querySelectorAll('#settings [data-field]').forEach((n) => {
    const f = n.dataset.field;
    if (seen.has(f) || f === 'model_dir' || f === 'max_context') return;
    seen.add(f);
    if (JSON.stringify(getPath(s, f)) !== JSON.stringify(getPath(SET.base, f))) out.push(f);
  });
  return out;
}
// an applied-at-once change (language mode) is part of the baseline, not a pending edit
function rebase(field) {
  if (SET.base) SET.base[field] = buildSettings().s[field];
}
function settingsChanged() {
  const mode = $('s-samp').value;
  const manual = mode === 'manual';
  $('s-force-row').classList.toggle('hidden', mode !== 'greedy');
  $('s-samp-hint').textContent = mode === 'greedy'
    ? tr('Select the most likely token at each step (temperature 0).', '매번 확률이 가장 높은 토큰을 선택합니다. 온도는 0입니다.')
    : manual ? tr('Edit sampling values under Advanced.', '고급 탭에서 샘플링 값을 조절하세요.')
      : tr('Use the model defaults for the current effort.', '추론 강도에 맞는 기본값을 사용합니다.');
  $('s-manual').classList.toggle('disabled', !manual);
  $('s-manual').querySelectorAll('input').forEach((i) => { i.disabled = !manual; });
  if (!SET.saved) return;
  const fields = changedFields();
  document.querySelectorAll('#settings .changed').forEach((n) => n.classList.remove('changed'));
  document.querySelectorAll('#settings [data-field]').forEach((n) => { if (fields.includes(n.dataset.field)) n.classList.add('changed'); });
  const k = fields.length;
  const pend = $('s-pending');
  pend.textContent = k ? tr(`${k} change${k > 1 ? 's' : ''}`, `변경 ${k}개`) : '';
  pend.title = fields.map(fieldLabel).join(', ');
  pend.classList.toggle('on', k > 0);
  $('s-revert').disabled = !k;
  $('s-save').classList.toggle('dirty', k > 0);
  const changed = SET.data.restart_fields.filter((f) => fields.includes(f));
  if (changed.length) {
    setMsg(tr(`Changing ${changed.map(fieldLabel).join(', ')} restarts the server (after you confirm).`,
      `${changed.map(fieldLabel).join(', ')} 변경 시 확인 후 서버를 다시 시작합니다.`), false);
  } else {
    const pending = (SET.data.restart_pending || []).map(fieldLabel);
    setMsg(pending.length ? tr(`The running server differs from: ${pending.join(', ')}. Save to restart it with these settings.`,
      `실행 중인 서버와 다른 항목: ${pending.join(', ')}. 저장하면 이 설정으로 다시 시작합니다.`) : '', false);
  }
}
function renderEstimate(e) {
  const box = $('s-mem');
  if (!e) { box.textContent = ''; return; }
  const phys = e.physical_bytes ? Math.round(e.physical_bytes / (1 << 30)) : 0;
  const parts = [tr(`Estimate with these settings: ${gb(e.total_bytes)} (GPU ${gb(e.gpu_bytes)})${phys ? ` of ${phys} GB` : ''}`,
    `이 설정의 예상 메모리: ${gb(e.total_bytes)} (GPU ${gb(e.gpu_bytes)})${phys ? ` / ${phys} GB` : ''}`)];
  const st = S.conn && S.conn.status;
  if (st && S.conn.state === 'ready') {
    if (st.engine === 'fake') parts.push(tr(`server now: fake engine, ${kfmt(st.max_context)} tokens`,
      `현재 서버: 가짜 엔진, ${kfmt(st.max_context)} 토큰`));
    else {
      let t = tr(`server now: ${kfmt(st.max_context)} tokens`, `현재 서버: ${kfmt(st.max_context)} 토큰`);
      if (st.memory_estimate_bytes) t += tr(`, estimate ${gb(st.memory_estimate_bytes)}`, `, 예상 ${gb(st.memory_estimate_bytes)}`);
      if (st.memory_bytes) t += tr(`, using ${gb(st.memory_bytes)}`, `, 사용 중 ${gb(st.memory_bytes)}`);
      parts.push(t);
    }
  }
  if (e.fits === false) parts.push(tr(`too large for this Mac: at most ${ctxLabel(e.max_fits || 0)}`,
    `이 Mac에는 너무 큽니다: 최대 ${ctxLabel(e.max_fits || 0)}`));
  box.textContent = parts.join(' · ');
  const tight = !!(e.physical_bytes && e.total_bytes > e.physical_bytes - 6e9);
  box.classList.toggle('err', tight || e.fits === false);
  if (tight) box.textContent += tr(' — leaves little memory for other apps', ' — 다른 앱이 쓸 메모리가 거의 남지 않습니다');
}
let estTimer = null;
function requestEstimate() {
  clearTimeout(estTimer);
  estTimer = setTimeout(() => {
    const { s, bad } = buildSettings();
    const c = $('s-ctx-custom');
    if (!bad.length) post({ cmd: 'estimate', settings: s, custom: c ? c.value : '' });
  }, 150);
}

// ---------------------------------------------------------------- settings: context size (changes live)

const DEFAULT_CTX = 65536; // settings.rs DEFAULT_CONTEXT

function ctxLabel(n) {
  if (n >= 1 << 20 && n % (1 << 20) === 0) return (n / (1 << 20)) + 'M';
  if (n > 0 && n % 1024 === 0) return n / 1024 + 'K';
  return n.toLocaleString('en-US');
}
// the Korean particle (으)로 after a size: 256K로, 1M으로, 200,000으로
function ro(label) { return /[M036]$/.test(label) ? '으로' : '로'; }
// the context size the server runs with (else the setting)
function curCtx() {
  return (S.conn && S.conn.state === 'ready' && S.conn.status && S.conn.status.max_context) || (SET.saved && SET.saved.max_context) || DEFAULT_CTX;
}
// "+2.1 GB · 36 GB 이상 필요": the extra memory compared with the default, and a caution when it does not or barely fits
function ctxNote(o, plan) {
  if (!o) return '';
  const bits = [o.context === DEFAULT_CTX ? tr('default', '기본') : (o.extra_bytes < 0 ? '−' : '+') + gb(Math.abs(o.extra_bytes))];
  const mac = plan.physical_gb;
  if (o.ssd) {
    // measured on a 32 GB M5 at 512K: ~20 min to read the prompt, ~20 tok/s answers; longer contexts read more slowly
    const r = o.context / 524288, mins = Math.round(20 * r * Math.pow(r, 0.25)), tps = o.context > 524288 ? '17-19' : '20';
    bits.push(tr(`SSD: ${gb(o.ssd.disk_bytes)} of disk while in use · runs alone · a full prompt takes ~${mins} min to read, answers ~${tps} tok/s`,
      `SSD: 사용 중 디스크 ${gb(o.ssd.disk_bytes)} · 혼자 처리 · 가득 찬 프롬프트 읽기 약 ${mins}분, 답변 약 ${tps} tok/s`));
  }
  else if (!o.fits) bits.push(o.needs_gb ? tr(`needs ${o.needs_gb} GB or more`, `${o.needs_gb} GB 이상 필요`) : tr('does not fit on this Mac', '이 Mac에는 맞지 않음'));
  else if (o.tight) bits.push(mac ? tr(`tight on this ${mac} GB Mac`, `이 Mac(${mac} GB)에서 빠듯함`) : tr('tight on this Mac', '이 Mac에서 빠듯함'));
  return bits.join(' · ');
}
// "288K · 이 Mac(32 GB) 최대": the largest size that fits (rounded down to 16K)
function ctxMaxNote(plan) {
  const mac = plan.physical_gb;
  return mac ? tr(`max for this ${mac} GB Mac · recommended for long chats and Claude Code`, `이 Mac(${mac} GB) 최대 · 긴 대화·Claude Code에 추천`)
    : tr('max for this Mac · recommended for long chats and Claude Code', '이 Mac 최대 · 긴 대화·Claude Code에 추천');
}
// 64K (default), 128K, Max for this Mac, 256K, 512K, 1M and Custom; `reset`: check the current size (after a change;
// 'open': the page opens)
function renderCtxOptions(plan, reset) {
  if (plan) SET.plan = plan;
  plan = SET.plan;
  const box = $('s-ctx-opts');
  if (!plan) return;
  if (!box.children.length) {
    for (const o of plan.options) {
      const lab = el('label', 'ctxopt preset');
      const r = document.createElement('input');
      r.type = 'radio'; r.name = 's-ctxopt'; r.value = String(o.context);
      r.onchange = () => setContext(o.context);
      lab.append(r, el('b', null, ctxLabel(o.context)), el('span', 'cnote'));
      box.append(lab);
      if (o.context !== 131072) continue;
      const ml = el('label', 'ctxopt max');
      const m = document.createElement('input');
      m.type = 'radio'; m.name = 's-ctxopt'; m.value = 'max';
      m.onchange = () => { if (SET.plan.mac_max) setContext(SET.plan.mac_max); };
      ml.append(m, el('b'), el('span', 'cnote'));
      box.append(ml);
    }
    const lab = el('label', 'ctxopt custom');
    const r = document.createElement('input');
    r.type = 'radio'; r.name = 's-ctxopt'; r.value = 'custom';
    const inp = document.createElement('input');
    inp.type = 'text'; inp.id = 's-ctx-custom'; inp.spellcheck = false; inp.placeholder = '300K';
    r.onchange = () => { inp.focus(); if (inp.value.trim()) setContext(inp.value.trim()); };
    inp.oninput = () => { r.checked = true; requestEstimate(); };
    inp.onkeydown = (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); inp.blur(); } };
    inp.onchange = () => { if (inp.value.trim()) { r.checked = true; setContext(inp.value.trim()); } };
    lab.append(r, el('b', null, tr('Custom', '직접 입력')), inp, el('span', 'cnote'));
    box.append(lab);
  }
  const labels = box.querySelectorAll('.ctxopt.preset');
  plan.options.forEach((o, i) => {
    labels[i].querySelector('.cnote').textContent = ctxNote(o, plan);
    labels[i].classList.toggle('nofit', !o.fits);
  });
  const max = box.querySelector('.ctxopt.max');
  if (max) {
    max.classList.toggle('hidden', !plan.mac_max);
    max.querySelector('b').textContent = plan.mac_max ? ctxLabel(plan.mac_max) : '';
    max.querySelector('.cnote').textContent = ctxMaxNote(plan);
  }
  const custom = box.querySelector('.ctxopt.custom'), inp = $('s-ctx-custom');
  const cur = SET.saved ? SET.saved.max_context : DEFAULT_CTX;
  if (reset) {
    const preset = plan.options.some((o) => o.context === cur);
    const atMax = !preset && plan.mac_max === cur;
    box.querySelectorAll('input[type=radio]').forEach((r) => {
      r.checked = preset ? r.value === String(cur) : atMax ? r.value === 'max' : r.value === 'custom';
    });
    if (!preset && !atMax) inp.value = ctxLabel(cur);
    else if (reset === 'open') inp.value = '';
    if (!preset && !atMax && !plan.custom && inp.value) requestEstimate(); // the custom size's note
  }
  custom.querySelector('.cnote').textContent = plan.custom ? ctxNote(plan.custom, plan)
    : plan.custom_error && inp.value.trim() ? '⚠ ' + plan.custom_error : tr('tokens, e.g. 300K or 1M', '토큰 수, 예: 300K, 1M');
  custom.classList.toggle('nofit', !!(plan.custom && !plan.custom.fits) || !!(plan.custom_error && inp.value.trim()));
}
// a choice applies at once: live on a running server (the model stays loaded), saved for the next start
function setContext(value) {
  const n = typeof value === 'number' ? value : null;
  if (n != null && n === (SET.saved && SET.saved.max_context) && n === curCtx()) { ctxStatus(''); return; }
  S.ctxChanging = true;
  ctxStatus(tr('Changing context…', '문맥 바꾸는 중…'));
  post({ cmd: 'set_context', max_context: String(value) });
}
function ctxStatus(text, err) {
  const st = $('s-ctx-status');
  st.textContent = text || '';
  st.classList.toggle('bad', !!err);
  // shown under the input too when Settings is closed
  if (text && $('settings').classList.contains('hidden')) {
    S.flash = text.split('\n')[0];
    ctxLine();
    clearTimeout(ctxStatus.timer);
    ctxStatus.timer = setTimeout(() => { S.flash = null; ctxLine(); }, 6000);
  }
}
function setSavedContext(n) {
  if (SET.saved) SET.saved.max_context = n;
  if (S.settings) S.settings.max_context = n;
}
function onCtxChanged(e) {
  S.ctxChanging = false;
  // (an invalid entry comes back without a size)
  const L = e.max_context != null ? ctxLabel(e.max_context) : '';
  if (e.ok) {
    setSavedContext(e.max_context);
    if (S.conn && S.conn.status) S.conn.status.max_context = e.max_context;
    ctxStatus(tr(`Changed to ${L}`, `${L}${ro(L)} 변경됨`));
    S.full = false;
    S.notice = ctxFrac() >= S.levels.notice;
    if (S.pending) { S.queue.unshift(S.pending); S.pending = null; } // the message that did not fit
  } else if (e.kind === 'saved') {
    setSavedContext(e.max_context);
    ctxStatus(tr(`Saved: the server starts with ${L}`, `저장됨: 서버를 ${L}${ro(L)} 시작합니다`));
  } else if (e.kind === 'restart') {
    // an older server: it cannot change the context while it runs
    setSavedContext(e.max_context);
    const later = () => ctxStatus(tr(`Saved: the next server start uses ${L}`, `저장됨: 다음 서버 시작부터 ${L}`));
    if (!e.can_restart) later();
    else {
      ctxStatus('');
      let text = tr(`This server cannot change the context while it runs (an older version). Restart it with ${L}? The model is unloaded and loaded again; the conversation stays.`,
        `이 서버는 실행 중에 문맥 크기를 바꿀 수 없습니다 (이전 버전). ${L}${ro(L)} 다시 시작할까요? 모델을 내렸다가 다시 읽습니다. 대화는 그대로입니다.`);
      if (!e.started_by_app) text += '\n\n' + tr('This server was started outside the app: restarting it affects every client.', '이 서버는 앱 밖에서 시작되었습니다: 다시 시작하면 모든 클라이언트에 영향이 있습니다.');
      confirmBox(tr(`Restart the server with ${L}?`, `${L}${ro(L)} 서버를 다시 시작할까요?`), text, [[tr('Later', '나중에'), later],
        [tr('Restart now', '지금 다시 시작'), () => { if (S.busy) stopTurn(); S.resend = !!S.pending; post({ cmd: 'restart_server' }); closeSettings(); }, 'primary']]);
    }
  } else if (e.kind === 'memory') {
    const fits = e.max_context_fits ? ctxLabel(e.max_context_fits) : null, cur = ctxLabel(curCtx());
    const line = tr(`Not enough memory for ${L}` + (fits ? ` · this Mac fits at most ${fits}` : '') + ` · kept ${cur}`,
      `${L}에는 메모리가 부족합니다` + (fits ? ` · 이 Mac은 최대 ${fits}` : '') + ` · ${cur} 유지`);
    ctxStatus('⚠ ' + line + (e.message ? '\n' + e.message : ''), true);
  } else ctxStatus('⚠ ' + (e.message || tr('the context was not changed', '문맥 크기를 바꾸지 못했습니다')), true);
  renderCtxOptions(null, true);
  if (e.ok || e.kind === 'saved') post({ cmd: 'connect_info' }); // the snippets carry the context
  ctxLine();
  pump();
}
function saveSettings() {
  const { s, bad } = buildSettings();
  if (bad.length) { showErrors(bad.map(([f, m]) => [f, 'must be ' + m])); setMsg('Fix the marked fields.', true); return; }
  setMsg('Saving…', false);
  post({ cmd: 'save_settings', settings: s });
}
function onSaved(e) {
  if (!e.ok) {
    showErrors(e.errors || []);
    const general = (e.errors || []).filter(([f]) => !f || !document.querySelector(`#settings [data-field="${f}"]`)).map(([, m]) => m);
    setMsg(general.length ? general.join(' · ') : 'Fix the marked fields.', true);
    return;
  }
  clearErrors();
  S.settings = e.settings;
  SET.saved = e.settings;
  SET.base = buildSettings().s;
  settingsChanged();
  ctxLine();
  S.lastEffort = e.settings.last_effort || e.settings.effort;
  if (!S.history.length && !S.busy) { S.effort = S.lastEffort; $('effort').value = S.effort; }
  const restart = (e.restart || []).map(fieldLabel);
  if (!restart.length) { setMsg(tr('Saved.', '저장했습니다.'), false); closeSettings(); return; }
  if (!e.can_restart) {
    setMsg(tr(`Saved. Restart the server to apply: ${restart.join(', ')}.`, `저장했습니다. 적용하려면 서버를 다시 시작하세요: ${restart.join(', ')}.`), false);
    return;
  }
  let text = tr(`The server runs with a different ${restart.join(', ')}. Restarting unloads the model and loads it again (the conversation stays; the reply in progress is stopped).`,
    `실행 중인 서버의 ${restart.join(', ')} 설정이 다릅니다. 다시 시작하면 모델을 내렸다가 다시 읽습니다 (대화는 그대로, 진행 중인 답변은 멈춤).`);
  if (!e.started_by_app) text += '\n\n' + tr('This server was started outside the app (micrinf start, the TUI or another client): restarting it affects every client.',
    '이 서버는 앱 밖에서 시작되었습니다 (micrinf start, TUI 등): 다시 시작하면 모든 클라이언트에 영향이 있습니다.');
  confirmBox(tr('Restart the server now?', '지금 서버를 다시 시작할까요?'), text, [
    [tr('Later', '나중에'), () => setMsg(tr(`Saved. Restart the server to apply: ${restart.join(', ')}.`, `저장했습니다. 적용하려면 서버를 다시 시작하세요: ${restart.join(', ')}.`), false)],
    [tr('Restart now', '지금 다시 시작'), () => { if (S.busy) stopTurn(); post({ cmd: 'restart_server' }); closeSettings(); }, 'primary'],
  ]);
}
// The model table (Settings > Model, and the first run's choice): the published models by bits, then the other model
// folders in the models folder (named after their folder); name (+ tags), memory at 64K, size on disk, state; the note
// of the hovered (else the selected, else the recommended) model under it. `opts.sel`: the highlighted repo (else the
// selected model); `opts.onPick(m)` on a click; `opts.mode` + `opts.onMode(mode)`: a language-mode choice below the
// table (the first run; Settings has its own row). A model not published yet (and not on this Mac) is shown as coming
// soon and cannot be clicked.
function renderModels(box, models, opts) {
  box.innerHTML = '';
  const loaded = S.conn && (S.conn.state === 'ready' || S.conn.state === 'loading') && S.conn.model_label;
  const list = models || [];
  const rec = (list.find((m) => m.recommended) || list[0] || {}).repo;
  const isSel = (m) => (opts.sel ? m.repo === opts.sel : m.selected);
  const bits = (m) => (m.other ? Infinity : parseFloat(m.label));
  const sorted = [...list].sort((a, b) => bits(a) - bits(b) || (a.label < b.label ? -1 : 1));
  const table = el('div', 'model-table');
  const head = el('div', 'model-row model-headrow');
  head.append(el('span'), el('span', null, tr('Model', '모델')),
    el('span', 'num', tr('Memory (64K)', '메모리 (64K)')), el('span', 'num', tr('On disk', '용량')), el('span', 'num', tr('State', '상태')));
  table.append(head);
  const hint = el('div', 'model-hint');
  const modesOf = (m) => m.modes || m.heads || ['korean'];
  const modeNote = (m) => (modesOf(m).includes('global') ? tr('language modes korean and global', '언어 모드 korean·global')
    : tr('korean only (one output head)', 'korean만 (출력 헤드 하나)'));
  const noteOf = (m) => `${m.label} · ${tr(m.note[0], m.note[1])} · ${modeNote(m)} · ${m.dir}`;
  const base = sorted.find(isSel) || sorted.find((m) => m.repo === rec) || sorted[0];
  if (base) hint.textContent = noteOf(base);
  for (const m of sorted) {
    const soon = m.available === false && !m.downloaded;
    const b = el('div', 'model-row model' + (isSel(m) && !soon ? ' sel' : '') + (soon ? ' soon' : ''));
    b.tabIndex = soon ? -1 : 0;
    b.setAttribute('role', 'button');
    const inUse = loaded === m.label;
    const state = inUse ? tr('in use', '사용 중')
      : m.downloaded ? (m.selected ? tr('selected', '선택됨') : tr('downloaded', '받음'))
        : m.install_state === 'legacy' ? tr('update required', '업데이트 필요')
        : m.install_state === 'partial' ? tr('incomplete', '이어받기') : tr('not downloaded', '받지 않음');
    const name = el('span', 'model-name');
    name.append(el('b', null, m.label));
    if (m.repo === rec) name.append(el('span', 'tag tag-rec', tr('recommended', '추천')));
    if (m.memory_gb > 25) name.append(el('span', 'tag', tr('48 GB+ Mac', '48 GB 이상 Mac')));
    if (m.other) name.append(el('span', 'tag tag-dir', tr('folder', '폴더')));
    const st = soon ? el('span', 'num state') : el('span', 'num state' + (inUse || m.downloaded ? ' ok' : ''), state);
    if (soon) st.append(el('span', 'tag', tr('coming soon', '곧 공개')));
    b.append(el('span', 'radio'), name, el('span', 'num', m.memory_gb ? `${m.memory_gb} GB` : '—'),
      el('span', 'num dim', `${Math.round(m.size_bytes / 1e9)} GB`), st);
    b.title = m.dir;
    b.onmouseenter = () => { hint.textContent = noteOf(m); };
    b.onmouseleave = () => { if (base) hint.textContent = noteOf(base); };
    if (!soon) {
      b.onclick = () => opts.onPick(m);
      b.onkeydown = (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); opts.onPick(m); } };
    }
    table.append(b);
  }
  box.append(table, hint);
  if (opts.onMode) {
    // the language mode, below the table (not one per row)
    const row = el('div', 'setup-mode');
    const sel = el('select');
    for (const x of ['korean', 'global']) {
      const o = el('option', null, `${x} — ${modeAbout(x)}`);
      o.value = x;
      sel.append(o);
    }
    sel.value = opts.mode === 'global' ? 'global' : 'korean';
    sel.onchange = () => opts.onMode(sel.value);
    row.append(el('span', null, tr('Language mode', '언어 모드')), sel);
    box.append(row);
  }
}
function chooseModel(m) {
  if (S.dl && S.dl.state === 'running') { setMsg(tr('A download is running.', '다운로드 중입니다.'), true); return; }
  const d = SET.data || {};
  const st = S.conn && S.conn.state;
  const running = !!d.can_restart && (st === 'ready' || st === 'loading');
  const loaded = running && S.conn.model_label;
  if (!m.downloaded) {
    const partial = m.install_state === 'partial';
    const legacy = m.install_state === 'legacy';
    let text = tr(`About ${Math.round(m.size_bytes / 1e9)} GB, saved to ${m.dir}`, `약 ${Math.round(m.size_bytes / 1e9)} GB, 위치 ${m.dir}`);
    if (m.free_bytes != null) text += tr(` · ${gbs(m.free_bytes)} free`, ` · 남은 공간 ${gbs(m.free_bytes)}`);
    if (partial || legacy) text += '\n' + UPDATE_NOTE();
    if (running) text += '\n' + tr('The current model keeps running while it downloads.', '받는 동안 지금 모델은 그대로 씁니다.');
    confirmBox(tr(`Download the ${m.label} model?`, `${m.label} 모델을 다운로드할까요?`), text, [
      [tr('Cancel', '취소')],
      [legacy ? tr('Update model', '모델 업데이트') : partial ? tr('Resume download', '이어서 다운로드') : tr('Download', '다운로드'), () => {
        S.dl = { state: 'running', t0: now(), b0: null, first_run: false };
        post({ cmd: 'download', repo: m.repo });
        closeSettings();
      }, 'primary'],
    ]);
    return;
  }
  if (running && loaded !== m.label) {
    let text = tr('The server restarts with it: the model is unloaded and loaded again (the conversation stays; the reply in progress is stopped). Other apps using the API lose it meanwhile.',
      '서버를 이 모델로 다시 시작합니다: 모델을 내렸다가 다시 읽습니다 (대화는 그대로, 진행 중인 답변은 멈춤). 그동안 API를 쓰는 다른 앱도 연결이 끊깁니다.');
    if (!d.started_by_app) text += '\n\n' + tr('This server was started outside the app (micrinf start, the TUI or another client).', '이 서버는 앱 밖에서 시작되었습니다 (micrinf start, TUI 등).');
    confirmBox(tr(`Switch to the ${m.label} model?`, `${m.label} 모델로 바꿀까요?`), text, [
      [tr('Cancel', '취소')],
      [tr('Switch and restart', '바꾸고 다시 시작'), () => { if (S.busy) stopTurn(); post({ cmd: 'select_model', repo: m.repo, restart: true }); closeSettings(); }, 'primary'],
    ]);
    return;
  }
  if (!m.selected) post({ cmd: 'select_model', repo: m.repo, restart: false });
}
// The Settings row "Language mode": the saved choice; disabled with a hint when the model has one output head.
// `modes`: what the selected model offers (null: not known, e.g. no model yet)
// speculative decoding: the setting, and what the running server uses (its status)
const SPEC_NAME = { dflash2: 'DFlash2', mtp: 'MTP', off: 'off' };
const SPEC_ABOUT = {
  dflash2: ['the DFlash2 draft model inside the model folder (dflash2/) proposes several tokens; the model checks them in one pass', '모델 폴더 안의 DFlash2 드래프트 모델(dflash2/)이 여러 토큰을 제안하고 모델이 한 번에 확인'],
  mtp: ['the model\'s own MTP head proposes the next tokens', '모델 자체의 MTP 헤드가 다음 토큰을 제안'],
  off: ['no drafts: one token per step (slower)', '드래프트 없음: 한 번에 한 토큰 (느림)'],
};
function specText(st) { return st && SPEC_NAME[st.speculate] ? SPEC_NAME[st.speculate] : null; }
function specAbout(k) { return SPEC_ABOUT[k] ? tr(SPEC_ABOUT[k][0], SPEC_ABOUT[k][1]) : ''; }
// the top bar: the speculative decoding of the server in use (from its status), while it runs
function renderHeatBadge() {
  const b = $('heat'), w = heatWord();
  b.textContent = w;
  b.className = w ? 'spec heat ' + String(S.conn.status.thermal_state).toLowerCase() : 'hidden';
  b.title = tr('How warm the Mac is, as macOS tells it: it answers more slowly when warm', 'macOS가 알려 주는 Mac의 발열 단계: 더울수록 답이 느려집니다');
}
function renderSpecBadge() {
  const b = $('spec');
  const c = S.conn, st = c && (c.state === 'ready' || c.state === 'loading') && c.status;
  const k = st && st.speculate;
  if (!k || !SPEC_NAME[k]) { b.classList.add('hidden'); return; }
  b.classList.remove('hidden');
  b.className = 'spec' + (k === 'off' ? ' off' : '');
  b.textContent = k === 'off' ? tr('speculative off', '추측 디코딩 꺼짐') : '⚡ ' + SPEC_NAME[k];
  b.title = tr('Speculative decoding in use: ', '사용 중인 추측 디코딩: ') + SPEC_NAME[k] + ' — ' + specAbout(k);
}
// Settings › Speculative decoding: the setting, what the running server uses (its status), and what a start with
// these settings would use (auto: DFlash2 when the model folder has the draft)
function renderSpecRow(spec) {
  const sel = $('s-spec');
  sel.querySelector('option[value=auto]').textContent = tr('auto — the DFlash2 draft when the model has one, else MTP', 'auto — 모델에 DFlash2 드래프트가 있으면 그것, 없으면 MTP');
  sel.querySelector('option[value=mtp]').textContent = tr('mtp — the model\'s own MTP head', 'mtp — 모델의 MTP 헤드');
  sel.querySelector('option[value=off]').textContent = tr('off — no drafts (slower)', 'off — 드래프트 없음 (느림)');
  sel.value = spec || 'auto';
  $('s-spec-label').textContent = tr('Speculative decoding', '추측 디코딩');
  renderSpecNow();
}
function renderSpecNow() {
  const d = SET.data || {};
  const c = S.conn, st = c && (c.state === 'ready' || c.state === 'loading') && c.status;
  const running = st && SPEC_NAME[st.speculate] ? st.speculate : null;
  const want = $('s-spec').value;
  const next = want === 'auto' ? (d.has_draft ? 'dflash2' : 'mtp') : want;
  const box = $('s-spec-now');
  box.textContent = '';
  if (running) {
    box.append(tr('In use now: ', '현재 사용 중: '), el('b', null, SPEC_NAME[running]));
    if (next !== running) box.append(tr(` · after a restart: ${SPEC_NAME[next]}`, ` · 다시 시작하면: ${SPEC_NAME[next]}`));
  } else {
    box.append(tr('Next start: ', '다음 시작: '), el('b', null, SPEC_NAME[next]));
  }
  const short = tr('Drafts checked by the model in one pass: faster answers, the same output.', '모델이 한 번에 확인하는 초안: 답이 빨라지고 결과는 같습니다.');
  let more = `${SPEC_NAME[running || next]}: ${specAbout(running || next)}.`;
  if (want === 'auto' && !d.has_draft) more += ' ' + tr('This model folder has no DFlash2 draft (dflash2/), so auto uses MTP.', '이 모델 폴더에는 DFlash2 드래프트(dflash2/)가 없어 auto는 MTP를 씁니다.');
  setHint('s-spec-hint', short, esc(more));
}
function renderModeRow(mode, modes) {
  const two = !modes || modes.includes('global');
  const sel = $('s-mode');
  sel.querySelector('option[value=korean]').textContent = `korean — ${modeAbout('korean')}`;
  sel.querySelector('option[value=global]').textContent = `global — ${modeAbout('global')}`;
  sel.value = two ? (mode || 'korean') : 'korean';
  sel.disabled = !two;
  $('s-mode-label').textContent = tr('Language mode', '언어 모드');
  setHint('s-mode-hint', two
    ? tr('Changing it restarts the server (after you confirm); the conversation stays.', '바꾸면 확인 후 서버를 다시 시작합니다. 대화는 그대로입니다.')
    : tr('This model has only the korean vocabulary; global needs a model with both heads.', '이 모델은 korean 어휘만 있습니다. global은 두 헤드가 있는 모델에서만 됩니다.'),
    two ? tr('The model is loaded again with only that output head.', '그 출력 헤드만으로 모델을 다시 읽습니다.') : '');
  $('s-mode-row').classList.toggle('off', !two);
}
function selectedModes(models) {
  const m = (models || []).find((x) => x.selected);
  return m ? (m.modes || m.heads) : null;
}
// The model table's mode select: the mode of the model in use restarts the server (after asking); otherwise the
// choice is saved for the next start.
function chooseMode(m, mode, sel) {
  const d = SET.data || {};
  const st = S.conn && S.conn.state;
  const running = !!d.can_restart && (st === 'ready' || st === 'loading');
  const inUse = running && S.conn.model_label === m.label;
  const current = inUse && S.conn.status && S.conn.status.lang_mode;
  if (inUse && current && current !== mode) {
    let text = tr(`${mode}: ${modeAbout(mode)}.\n\nThe server restarts: the model is unloaded and loaded again with only that output head (the conversation stays; the reply in progress is stopped). Other apps using the API lose it meanwhile.`,
      `${mode}: ${modeAbout(mode)}.\n\n서버를 다시 시작합니다: 모델을 내렸다가 그 출력 헤드만으로 다시 읽습니다 (대화는 그대로, 진행 중인 답변은 멈춤). 그동안 API를 쓰는 다른 앱도 연결이 끊깁니다.`);
    if (!d.started_by_app) text += '\n\n' + tr('This server was started outside the app (micrinf start, the TUI or another client).', '이 서버는 앱 밖에서 시작되었습니다 (micrinf start, TUI 등).');
    confirmBox(tr(`Switch to the ${mode} mode?`, `${mode} 모드로 바꿀까요?`), text, [
      [tr('Cancel', '취소'), () => { sel.value = current; }],
      [tr('Switch and restart', '바꾸고 다시 시작'), () => { if (S.busy) stopTurn(); post({ cmd: 'set_lang_mode', mode, restart: true }); closeSettings(); }, 'primary'],
    ]);
    return;
  }
  post({ cmd: 'set_lang_mode', mode, restart: false });
}
// Settings › Language mode (below the model table): applies at once, for the selected model (restart after asking)
$('s-mode').addEventListener('change', (ev) => {
  ev.stopPropagation();
  const sel = $('s-mode');
  const m = ((SET.data && SET.data.models) || []).find((x) => x.selected) || { label: null };
  chooseMode(m, sel.value, sel);
});
function onLangModeSaved(e) {
  if (SET.saved) SET.saved.lang_mode = e.lang_mode;
  if (S.settings) S.settings.lang_mode = e.lang_mode;
  if (S.conn && S.conn.state === 'setup' && S.setup) { S.setup.models = e.models; return setupPanel(); }
  if (SET.data) SET.data.models = e.models;
  renderModels($('s-models'), e.models, { onPick: chooseModel });
  renderModeRow(e.lang_mode, selectedModes(e.models) || (SET.data && SET.data.model_modes));
  rebase('lang_mode');
  settingsChanged();
  const running = S.conn && S.conn.status && S.conn.status.lang_mode;
  setMsg(!running || running === e.lang_mode ? tr('Saved.', '저장했습니다.')
    : tr(`Saved: the next server start uses the ${e.lang_mode} mode.`, `저장했습니다: 다음 서버 시작부터 ${e.lang_mode} 모드를 씁니다.`), false);
}
function onModelSelected(e) {
  if (SET.saved) SET.saved.model_dir = e.model_dir;
  if (S.settings) S.settings.model_dir = e.model_dir;
  if (SET.data) {
    SET.data.models = e.models;
    if (e.has_draft != null) SET.data.has_draft = !!e.has_draft;
  }
  renderModels($('s-models'), e.models, { onPick: chooseModel });
  renderModeRow(SET.saved && SET.saved.lang_mode, selectedModes(e.models));
  renderSpecNow();
  rebase('lang_mode');
  settingsChanged();
  requestEstimate();
  const inUse = S.conn && S.conn.model_label === e.label;
  setMsg(inUse ? tr('Saved.', '저장했습니다.') : tr(`Saved: the next server start uses the ${e.label} model.`, `저장했습니다: 다음 서버 시작부터 ${e.label} 모델을 씁니다.`), false);
}
function onPicked(e) {
  if (e.field === 'models_dir') $('s-modelsdir').value = e.path;
  settingsChanged();
  requestEstimate();
}

document.querySelectorAll('#settings input:not(#s-search), #settings select').forEach((i) => {
  i.addEventListener('change', () => { settingsChanged(); requestEstimate(); });
  i.addEventListener('input', settingsChanged);
});
document.querySelectorAll('#settings [data-pick]').forEach((b) => {
  b.onclick = () => post({ cmd: 'pick_folder', field: b.dataset.pick, prompt: tr('Choose the folder with the Micrinf models', 'Micrinf 모델이 있는 폴더를 선택하세요') });
});
$('s-spec').addEventListener('change', renderSpecNow);
$('s-cancel').onclick = requestCloseSettings;
$('s-save').onclick = saveSettings;
$('s-revert').onclick = revertSettings;

// the section tabs (jump; the one in view is marked) and the search box (hides the settings that do not match)
document.querySelectorAll('#s-tabs button').forEach((b) => {
  b.onclick = () => {
    const sec = $(b.dataset.sec);
    if (sec.tagName === 'DETAILS') sec.open = true;
    sec.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };
});
function markTab() {
  const top = $('s-inner').getBoundingClientRect().top;
  let cur = null;
  document.querySelectorAll('#s-inner > .sec').forEach((sec) => {
    if (!sec.classList.contains('nomatch') && sec.getBoundingClientRect().top - top <= 90) cur = sec.id;
  });
  document.querySelectorAll('#s-tabs button').forEach((b) => b.classList.toggle('cur', b.dataset.sec === cur));
}
$('s-inner').addEventListener('scroll', markTab);
let advBefore = null; // whether Advanced was open before a search opened it
function applySearch() {
  const q = $('s-search').value.trim().toLowerCase();
  const words = q.split(/\s+/).filter(Boolean);
  const matches = (text) => words.every((w) => text.includes(w));
  const adv = $('sec-adv');
  if (words.length && advBefore === null) advBefore = adv.open;
  $('s-inner').classList.toggle('searching', words.length > 0);
  let any = false;
  document.querySelectorAll('#s-inner > .sec').forEach((sec) => {
    const rows = [...sec.querySelectorAll('.row:not(.sub)')];
    const title = sec.querySelector('h3').textContent.toLowerCase();
    let hit = false;
    if (!words.length) {
      rows.forEach((r) => { r.classList.remove('nomatch', 'hit'); if (r.nextElementSibling && r.nextElementSibling.classList.contains('sub')) r.nextElementSibling.classList.remove('nomatch'); });
      hit = true;
    } else if (rows.length) {
      const whole = matches(title);
      for (const r of rows) {
        const sub = r.nextElementSibling && r.nextElementSibling.classList.contains('sub') ? r.nextElementSibling : null;
        const ok = matches((r.textContent + ' ' + (r.dataset.kw || '') + ' ' + (sub ? sub.textContent : '')).toLowerCase());
        r.classList.toggle('nomatch', !ok && !whole);
        if (sub) sub.classList.toggle('nomatch', !ok && !whole);
        r.classList.toggle('hit', ok);
        if (ok || whole) hit = true;
      }
    } else hit = matches((sec.textContent).toLowerCase());
    sec.classList.toggle('nomatch', !hit);
    if (hit) any = true;
  });
  if (words.length) { if ($('sec-adv') && !adv.classList.contains('nomatch')) adv.open = true; }
  else if (advBefore !== null) { adv.open = advBefore; advBefore = null; }
  $('s-nomatch').classList.toggle('hidden', any || !words.length);
  document.querySelectorAll('#s-tabs button').forEach((b) => b.classList.toggle('gone', $(b.dataset.sec).classList.contains('nomatch')));
  markTab();
}
$('s-search').addEventListener('input', applySearch);
// The quick panel's buttons. The built-in ones show their own name and request, ready to be edited; what is left as it
// was is saved empty, so that it follows the app's language and later versions.
const ACTIONS_MAX = 4;
const ACTION_EXAMPLES = () => [
  [tr('Summary', '요약'), tr('Sum the text up in three lines. Output only the summary.', '글을 세 줄로 요약하세요. 요약만 출력하세요.')],
  [tr('Polite', '존댓말로'), tr('Rewrite the text politely, as for a colleague or customer. Output only the result.', '글을 동료나 고객에게 보내는 정중한 존댓말로 바꾸세요. 결과만 출력하세요.')],
  [tr('Reply', '답장 쓰기'), tr('Write a short, friendly reply to this message in its language.', '이 메시지에 보낼 짧고 친절한 답장을 같은 언어로 쓰세요.')],
  [tr('To Japanese', '일본어로'), tr('Translate the text into natural Japanese. Output only the translation.', '글을 자연스러운 일본어로 번역하세요. 번역문만 출력하세요.')],
];
function builtIn(id, lang) {
  return (((SET.data || {}).quick_buttons || {})[lang || (KO ? 'ko' : 'en')] || []).find((b) => b.id === id);
}
function actionRow(a) {
  const d = builtIn(a.id) || { name: '', prompt: '' };
  const item = el('div', 'qa-item');
  item.dataset.id = a.id || '';
  const name = el('input'), prompt = el('textarea');
  name.type = 'text';
  name.maxLength = 20;
  name.value = a.name || d.name;
  name.placeholder = d.name || tr('Name', '이름');
  prompt.rows = (a.prompt || d.prompt).length > (KO ? 75 : 130) ? 3 : 2;
  prompt.maxLength = 2000;
  prompt.value = a.prompt || d.prompt;
  prompt.placeholder = d.prompt || tr('What to do with the selected text', '선택한 글로 무엇을 할지');
  const back = el('button', null, '↺'), del = el('button', null, '×');
  back.type = del.type = 'button';
  back.title = tr('Back to the default', '기본값으로');
  del.title = tr('Remove', '지우기');
  const changed = () => { back.disabled = !a.id || (name.value === d.name && prompt.value === d.prompt); settingsChanged(); };
  name.addEventListener('input', changed);
  prompt.addEventListener('input', changed);
  back.onclick = () => { name.value = d.name; prompt.value = d.prompt; changed(); };
  del.onclick = () => { item.remove(); actionsChanged(); };
  back.disabled = !a.id || (name.value === d.name && prompt.value === d.prompt);
  item.append(name, prompt, back, del);
  return item;
}
function actionsChanged() {
  const n = $('s-qa-list').children.length;
  $('s-qa-list').querySelectorAll('.qa-item button:last-child').forEach((b) => { b.disabled = n < 2; });
  $('s-qa-examples').querySelectorAll('button').forEach((b) => { b.disabled = n >= ACTIONS_MAX; });
  $('s-qa-add-text').textContent = n >= ACTIONS_MAX ? tr('Remove one (×) to add:', '하나를 지우면(×) 추가:') : tr('Add:', '추가:');
  settingsChanged();
}
function fillActions(list) {
  $('s-qa-list').replaceChildren(...(list || []).slice(0, ACTIONS_MAX).map(actionRow));
  const add = (name, prompt, text) => {
    const b = el('button', null, text);
    b.type = 'button';
    b.title = prompt || tr('An empty button of your own', '직접 쓰는 빈 버튼');
    b.onclick = () => {
      const row = actionRow({ id: '', name, prompt });
      $('s-qa-list').append(row);
      actionsChanged();
      row.querySelector(name ? 'textarea' : 'input').focus();
    };
    return b;
  };
  $('s-qa-examples').replaceChildren(...ACTION_EXAMPLES().map(([n, p]) => add(n, p, n)), add('', '', tr('Empty', '빈 버튼')));
  $('s-qa-reset').textContent = tr('All defaults', '모두 기본값');
  setHint('s-qa-hint', tr('These are the defaults: edit a name or request directly. ↺ brings a default back, × removes a button.', '지금 보이는 것이 기본값입니다. 이름과 요청 문구를 바로 고치세요. ↺ 기본값으로, × 지우기.'),
    tr('Example: in Explain, change "2-4 short sentences" to "one sentence a child understands". <code>{target}</code> becomes Korean, or English when the text is Korean. The buttons under Add are examples: click one, then edit it. Up to 4 buttons.',
      '수정 예: 추가설명의 "짧은 문장 2~4개나 목록으로"를 "초등학생도 알 수 있는 한 문장으로"로 바꾸기. <code>{target}</code>은 글이 한국어면 영어, 아니면 한국어로 바뀝니다. "추가" 옆 버튼은 예시이니 눌러서 넣은 뒤 고치면 됩니다. 최대 4개.'));
  actionsChanged();
}
function readActions() {
  return [...$('s-qa-list').children].map((item) => {
    const id = item.dataset.id, d = ['ko', 'en'].map((l) => builtIn(id, l)).filter(Boolean);
    const own = (v, k) => (d.some((b) => b[k] === v.trim()) ? '' : v.trim());
    return { id, name: own(item.querySelector('input').value, 'name'), prompt: own(item.querySelector('textarea').value, 'prompt') };
  });
}
$('s-qa-reset').addEventListener('click', () => fillActions(((SET.data || {}).quick_buttons || { ko: [] }).ko.map((b) => ({ id: b.id, name: '', prompt: '' }))));
// The quick panel's shortcut, written as hotkey.rs reads it ("alt+shift+Space"). A click on the keys records new ones:
// the app releases the current shortcut meanwhile, so that pressing it reaches this page.
const SHORTCUT = { value: '', default: 'alt+shift+Space', recording: false };
const KEY_NAMES = { Equal: '=', Minus: '-', BracketRight: ']', BracketLeft: '[', Quote: "'", Semicolon: ';', Backslash: '\\', Comma: ',', Slash: '/', Period: '.', Backquote: '`', Space: 'Space' };
function shortcutKey(code) {
  const m = /^(?:Key([A-Z])|Digit([0-9])|(F(?:[1-9]|1[0-2])))$/.exec(code);
  return m ? m[1] || m[2] || m[3] : KEY_NAMES[code];
}
function shortcutLabel(v) {
  const parts = v.split('+'), code = parts.pop();
  return [['ctrl', '⌃'], ['alt', '⌥'], ['shift', '⇧'], ['cmd', '⌘']].filter(([m]) => parts.includes(m)).map(([, s]) => s).join('') + (shortcutKey(code) || code);
}
function showShortcut() {
  const on = $('s-quick').checked;
  $('s-quick-key').textContent = SHORTCUT.recording ? tr('Press the keys… (Esc: cancel)', '키를 누르세요… (Esc: 취소)') : shortcutLabel(SHORTCUT.value);
  $('s-quick-key').disabled = !on;
  $('s-quick-default').disabled = !on || SHORTCUT.value === SHORTCUT.default;
}
function fillShortcut(v) {
  recordShortcut(false);
  SHORTCUT.value = v || SHORTCUT.default;
  $('s-quick').checked = !!v;
  showShortcut();
}
function recordShortcut(on) {
  if (SHORTCUT.recording === on) return;
  SHORTCUT.recording = on;
  post({ cmd: 'quick_record', on });
  showShortcut();
}
function onShortcutKey(e) {
  if (!SHORTCUT.recording) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (e.key === 'Escape') return recordShortcut(false);
  if (!shortcutKey(e.code)) return; // a modifier alone, or a key that cannot be used
  if (!(e.metaKey || e.ctrlKey || e.altKey || /^F\d/.test(e.code))) {
    $('s-quick-key').textContent = tr('Add ⌘, ⌃ or ⌥…', '⌘, ⌃, ⌥ 중 하나와 함께…');
    return;
  }
  SHORTCUT.value = [e.ctrlKey && 'ctrl', e.altKey && 'alt', e.shiftKey && 'shift', e.metaKey && 'cmd', e.code].filter(Boolean).join('+');
  recordShortcut(false);
  settingsChanged();
}
document.addEventListener('keydown', onShortcutKey, true);
window.addEventListener('blur', () => recordShortcut(false));
// a click anywhere else ends the recording too (Save and Close must find the shortcut registered again)
document.addEventListener('mousedown', (e) => { if (e.target !== $('s-quick-key')) recordShortcut(false); }, true);
$('s-quick-key').addEventListener('click', () => recordShortcut(!SHORTCUT.recording));
$('s-quick-default').addEventListener('click', () => { recordShortcut(false); SHORTCUT.value = SHORTCUT.default; showShortcut(); settingsChanged(); });
$('s-quick').addEventListener('change', () => { recordShortcut(false); showShortcut(); });

// ---------------------------------------------------------------- first run: download the model

function gbs(b) { return (b / 1e9).toFixed(1) + ' GB'; }
const BTN_QUIT = () => [tr('Quit', '종료'), () => post({ cmd: 'quit_app' })];
const BTN_CHOOSE = () => [tr('Choose existing folder…', '기존 폴더 선택…'), () => post({ cmd: 'pick_model' })];
// the first run: the model table with the recommended (or a remembered, half-downloaded) model highlighted; a click
// highlights another; nothing downloads before the Download button
function setupModel() {
  const c = S.setup || {};
  const list = (c.models || []).filter((m) => m.available !== false);
  return list.find((m) => m.repo === S.setupRepo) || list.find((m) => m.repo === c.suggest) || list.find((m) => m.recommended) || list[0];
}
function setupDownload() {
  const m = setupModel();
  if (!m) return;
  S.dl = { state: 'running', t0: now(), b0: null };
  post({ cmd: 'download', repo: m.repo });
}
function setupPanel(extra) {
  const c = S.setup || {};
  const m = setupModel() || { label: '', size_bytes: 42e9 };
  const partial = m.install_state === 'partial';
  const legacy = m.install_state === 'legacy';
  const free = m.free_bytes != null ? gbs(m.free_bytes) : '?';
  const need = m.size_bytes;
  let text = tr('Choose the model to download. Fewer bits need less memory; more bits stay closer to the original. You can switch later in Settings.',
    '다운로드할 모델을 고르세요. 비트가 적을수록 메모리를 덜 쓰고, 많을수록 원본에 가깝습니다. 나중에 설정에서 바꿀 수 있습니다.');
  text += '\n\n' + tr(`${m.label}: about ${Math.round(m.size_bytes / 1e9)} GB, saved to ${m.dir || '~/.micrinf/models'} · ${free} free`,
    `${m.label}: 약 ${Math.round(m.size_bytes / 1e9)} GB, 위치 ${m.dir || '~/.micrinf/models'} · 남은 공간 ${free}`);
  if (partial || legacy) text += '\n' + UPDATE_NOTE();
  if (!partial && !legacy && m.free_bytes != null && m.free_bytes < need) text += '\n' + tr(`Not enough free space: about ${gbs(need)} more is needed.`, `공간이 부족합니다: 약 ${gbs(need)}가 더 필요합니다.`);
  extra = extra || (S.dl && S.dl.note);
  if (extra) text += '\n\n' + extra;
  panel(tr('Choose a model', '모델 선택'), text, S.dl && S.dl.log,
    [[legacy ? tr(`Update ${m.label}`, `${m.label} 업데이트`) : partial ? tr(`Resume ${m.label} download`, `${m.label} 이어서 다운로드`) : tr(`Download ${m.label}`, `${m.label} 다운로드`), setupDownload, 'primary'],
      BTN_CHOOSE(), BTN_QUIT()]);
  const box = $('panel-models');
  const mode = (S.settings && S.settings.lang_mode) || (KO ? 'korean' : 'global');
  renderModels(box, c.models, { sel: m.repo, mode, onPick: (x) => { S.setupRepo = x.repo; if (S.dl) S.dl.note = null; setupPanel(); },
    onMode: (md) => post({ cmd: 'set_lang_mode', mode: md, restart: false }) });
  box.classList.remove('hidden');
}
// the download panel of a model chosen in Settings is up (the polled ready / loading states leave it)
function dlPanel() { return !!(S.dl && S.dl.first_run === false); }
function closeDl() {
  S.dl = null;
  $('panel').classList.add('hidden');
  if (S.conn) onConn(S.conn);
}
function onDownload(e) {
  const prev = S.dl || {};
  S.dl = Object.assign(prev, { state: e.state, log: e.log, first_run: e.first_run !== false });
  if (e.first_run === false) return onChoiceDownload(e, prev);
  if (e.state === 'running') {
    if (prev.b0 == null) { prev.b0 = e.done; prev.t0 = now(); }
    const dt = now() - prev.t0, rate = dt > 2 ? (e.done - prev.b0) / dt : 0;
    const left = rate > 0 ? (e.total - e.done) / rate : 0;
    let t = `${gbs(e.done)} / ${gbs(e.total)}`;
    if (rate > 0) t += ` · ${(rate / 1e6).toFixed(0)} MB/s · ${tr('about', '약')} ${secs(left)} ${tr('left', '남음')}`;
    if (e.file) t += ` · ${e.file}`;
    panel(tr('Downloading the model', '모델 다운로드 중'), tr(`to ${e.dest}`, `저장 위치 ${e.dest}`), null,
      [[tr('Pause', '일시 정지'), () => post({ cmd: 'cancel_download' })]], { frac: e.total ? e.done / e.total : 0, text: t });
  } else if (e.state === 'done') {
    panel(tr('Download complete', '다운로드 완료'), tr('Starting the server…', '서버를 시작합니다…'), null, [], { frac: 1, text: gbs(e.done) });
  } else if (e.state === 'paused') {
    setupPartial(e);
    S.dl.note = tr('Paused. Resume continues where it stopped.', '일시 정지했습니다. 이어서 다운로드하면 멈춘 곳부터 받습니다.');
    setupPanel();
  } else {
    setupPartial(e);
    S.dl.note = '⚠ ' + (e.msg || tr('the download failed', '다운로드에 실패했습니다'));
    setupPanel();
  }
}

// a stopped first-run download: its model's row shows what is there (the app sends the whole table again too)
function setupPartial(e) {
  const m = S.setup && (S.setup.models || []).find((x) => x.repo === e.repo);
  if (m && e.done) m.install_state = 'partial';
}

// the download of a model chosen in Settings (the server, if any, keeps running meanwhile)
function onChoiceDownload(e, dl) {
  const L = e.label;
  if (e.state === 'running') {
    if (dl.b0 == null) { dl.b0 = e.done; dl.t0 = now(); }
    const dt = now() - dl.t0, rate = dt > 2 ? (e.done - dl.b0) / dt : 0;
    let t = `${gbs(e.done)} / ${gbs(e.total)}`;
    if (rate > 0) t += ` · ${(rate / 1e6).toFixed(0)} MB/s · ${tr('about', '약')} ${secs((e.total - e.done) / rate)} ${tr('left', '남음')}`;
    if (e.file) t += ` · ${e.file}`;
    panel(tr(`Downloading the ${L} model`, `${L} 모델 다운로드 중`), tr(`to ${e.dest}`, `저장 위치 ${e.dest}`), null,
      [[tr('Pause', '일시 정지'), () => post({ cmd: 'cancel_download' })]], { frac: e.total ? e.done / e.total : 0, text: t });
  } else if (e.state === 'done') {
    const running = S.conn && (S.conn.state === 'ready' || S.conn.state === 'loading');
    if (running && S.conn.model_label === L) return closeDl();
    panel(tr('Download complete', '다운로드 완료'),
      running ? tr(`The ${L} model is selected. Restart the server with it now? The model is unloaded and loaded again; other apps using the API lose it meanwhile.`,
        `${L} 모델을 선택했습니다. 지금 이 모델로 서버를 다시 시작할까요? 모델을 내렸다가 다시 읽으며, 그동안 API를 쓰는 다른 앱도 연결이 끊깁니다.`)
        : tr(`The ${L} model is selected; the next server start uses it.`, `${L} 모델을 선택했습니다. 다음 서버 시작부터 씁니다.`),
      null,
      running ? [[tr('Later', '나중에'), closeDl], [tr('Restart now', '지금 다시 시작'), () => { closeDl(); if (S.busy) stopTurn(); post({ cmd: 'restart_server' }); }, 'primary']]
        : [[tr('Close', '닫기'), closeDl], [tr('Start server', '서버 시작'), () => { closeDl(); post({ cmd: 'start_server' }); }, 'primary']],
      { frac: 1, text: gbs(e.done) });
  } else {
    const paused = e.state === 'paused';
    const resume = () => { S.dl = { state: 'running', t0: now(), b0: null, first_run: false }; post({ cmd: 'download', repo: e.repo }); };
    panel(paused ? tr('Download paused', '다운로드 일시 정지') : tr('Download failed', '다운로드 실패'),
      paused ? tr('Resume continues where it stopped.', '이어서 다운로드하면 멈춘 곳부터 받습니다.') : '⚠ ' + (e.msg || tr('the download failed', '다운로드에 실패했습니다')),
      e.log, [[tr('Close', '닫기'), closeDl], [tr('Resume download', '이어서 다운로드'), resume, 'primary']]);
  }
}

// ---------------------------------------------------------------- a newer release (the update check)

// a line above the chat: the version, how to upgrade (brew, else the release page), and "don't remind me" for this
// version; × hides it until the app starts again
function renderUpdate(u) {
  const box = $('update');
  box.innerHTML = '';
  if (!u || !u.latest || S.updateHidden === u.latest) { box.classList.add('hidden'); return; }
  box.append(el('b', null, tr(`Micrinf v${u.latest} is available.`, `Micrinf v${u.latest}이(가) 나왔습니다.`)));
  if (u.brew) {
    box.append(el('code', null, u.upgrade));
    const copy = el('button', null, tr('Copy', '복사'));
    copy.onclick = () => post({ cmd: 'copy', text: u.upgrade });
    box.append(copy);
  }
  const notes = el('button', null, u.brew ? tr('Release notes', '릴리스 노트') : tr('Download page', '다운로드 페이지'));
  notes.onclick = () => post({ cmd: 'open_url', url: u.url });
  const later = el('button', null, tr("Don't remind me for this version", '이 버전은 다시 알리지 않기'));
  later.onclick = () => post({ cmd: 'dismiss_update', version: u.latest });
  const x = el('button', 'x', '×');
  x.title = tr('Hide', '숨기기');
  x.onclick = () => { S.updateHidden = u.latest; box.classList.add('hidden'); };
  box.append(notes, later, x);
  box.classList.remove('hidden');
}

// ---------------------------------------------------------------- server start / stop (header)

function renderSrv() {
  const b = $('srv');
  const st = S.conn && S.conn.state;
  if (st === 'ready' || st === 'loading') { b.textContent = tr('Stop', '정지'); b.title = tr('Stop the server (unloads the model)', '서버 정지 (모델을 내립니다)'); b.classList.remove('hidden'); }
  else if (st === 'stopped' || st === 'error') { b.textContent = tr('Start', '시작'); b.title = tr('Start the server', '서버 시작'); b.classList.remove('hidden'); }
  else b.classList.add('hidden');
}
$('srv').onclick = () => {
  const st = S.conn && S.conn.state;
  if (st === 'stopped' || st === 'error') { post({ cmd: 'start_server' }); return; }
  confirmBox(tr('Stop the server?', '서버를 정지할까요?'),
    tr(`The model is unloaded (${memApprox()} freed). Other apps using the API (Zed, Claude Code) lose it too.`,
      `모델을 메모리에서 내립니다 (${memApprox()} 확보). API를 쓰는 다른 앱(Zed, Claude Code)도 연결이 끊깁니다.`),
    [[tr('Cancel', '취소')], [tr('Stop server', '서버 정지'), () => { if (S.busy) stopTurn(); post({ cmd: 'stop_server' }); }, 'danger']]);
};

// ---------------------------------------------------------------- text only: no images or files

let noticeTimer = null;
function notice(text) {
  const n = $('notice');
  n.textContent = text;
  n.classList.remove('hidden');
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => n.classList.add('hidden'), 5000);
}
const NO_IMAGES = () => tr('Images (photos) and files are not supported — text only.', '이미지(사진)는 지원하지 않습니다 — 텍스트만 입력할 수 있어요.');
input.addEventListener('paste', (e) => {
  const items = [...((e.clipboardData && e.clipboardData.items) || [])];
  if (items.some((i) => i.kind === 'file')) {
    e.preventDefault();
    const text = e.clipboardData.getData('text/plain');
    if (text) document.execCommand('insertText', false, text);
    notice(NO_IMAGES());
  }
});
// a dropped file would otherwise navigate the web view away from the app
document.addEventListener('dragover', (e) => { if ([...e.dataTransfer.types].includes('Files')) e.preventDefault(); });
document.addEventListener('drop', (e) => {
  if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); notice(NO_IMAGES()); }
});

// ---------------------------------------------------------------- connect other apps

function renderConnect(snips) {
  const box = $('s-connect');
  box.innerHTML = '';
  $('s-connect-hint').textContent = tr(
    'This app is for chatting and managing the server. For coding and editing files, we recommend Claude Code or Zed: apply the settings below with one click. The server keeps running when this window is closed.',
    '이 앱은 채팅과 서버 관리용입니다. 코딩·파일 수정 같은 개발 작업은 Claude Code나 Zed 연결을 추천합니다. 아래에서 한 번에 적용할 수 있습니다. 창을 닫아도 서버는 계속 실행됩니다.');
  for (const sn of snips || []) {
    const d = el('div', 'snip');
    const h = el('div', 'shead');
    const copy = el('button', null, tr('Copy', '복사'));
    copy.onclick = () => { post({ cmd: 'copy', text: sn.text }); copy.textContent = tr('Copied', '복사됨'); setTimeout(() => { copy.textContent = tr('Copy', '복사'); }, 1500); };
    h.append(el('b', null, sn.title), el('span', 'dim', sn.where), copy);
    d.append(h);
    if (APPLY_IDS.includes(sn.id)) d.append(applyRow(sn.id));
    d.append(el('pre', null, sn.text), el('div', 'snote', sn.note));
    if (sn.min_context && sn.context < sn.min_context) {
      // Claude Code's auto-compact window is at least 100K: a smaller context fills before it compacts
      const L = ctxLabel(sn.min_context), now = ctxLabel(sn.context);
      const w = el('div', 'snote bad', tr(`Claude Code needs a context of ${L} or more (now ${now}) ·`, `Claude Code에는 문맥 ${L} 이상이 필요합니다 (지금 ${now}) ·`));
      const mx = SET.plan && SET.plan.mac_max >= sn.min_context ? SET.plan.mac_max : 0;
      const b = mx
        ? el('button', 'link', tr(`Use ${ctxLabel(mx)} (max for this Mac, recommended)`, `${ctxLabel(mx)}로 늘리기 (이 Mac 최대, 추천)`))
        : el('button', 'link', tr('Increase context', '문맥 늘리기'));
      b.onclick = () => (mx ? setContext(mx) : openContext());
      w.append(b);
      d.append(w);
    }
    box.append(d);
  }
  post({ cmd: 'connect_status' });
}

// Apply: write Micrinf's block into the app's settings file (a backup first; Undo restores it)
const APPLY_IDS = ['zed', 'claude'];
function applyRow(id) {
  const r = el('div', 'apply');
  r.id = 'apply-' + id;
  const st = el('span', 'astate', '…');
  const btn = el('button', 'abtn-apply', tr('Apply', '적용'));
  const undo = el('button', 'abtn-undo hidden', tr('Undo', '되돌리기'));
  r.append(st);
  if (id !== 'claude') {
    const lab = el('label', 'check');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.className = 'adefault';
    lab.append(cb, document.createTextNode(' ' + tr('make default', '기본 모델로')));
    r.append(lab);
  }
  btn.onclick = () => {
    const cb = r.querySelector('.adefault');
    btn.disabled = true;
    post({ cmd: 'connect_apply', id, make_default: !!(cb && cb.checked) });
  };
  undo.onclick = () => { undo.disabled = true; post({ cmd: 'connect_undo', id }); };
  r.append(btn, undo, el('div', 'amsg dim'));
  if (id === 'claude') {
    const c = el('div', 'acmd hidden');
    const code = el('code');
    const copy = el('button', null, tr('Copy', '복사'));
    copy.onclick = () => { post({ cmd: 'copy', text: code.textContent }); copy.textContent = tr('Copied', '복사됨'); setTimeout(() => { copy.textContent = tr('Copy', '복사'); }, 1500); };
    c.append(code, copy);
    r.append(c);
  }
  return r;
}
function renderConnectStatus(e) {
  for (const it of e.items || []) {
    const r = $('apply-' + it.id);
    if (!r) continue;
    const st = r.querySelector('.astate');
    const path = it.path ? ' · ' + it.path : '';
    const label = {
      applied: tr('✓ applied', '✓ 적용됨'),
      outdated: tr(`! outdated (${it.detail})`, `! 예전 설정 (${it.detail})`),
      not_set: tr('not set', '설정 안 됨'),
    }[it.state] || ('✕ ' + (it.detail || 'error'));
    const dflt = it.id !== 'claude' && it.default ? tr(' · default model', ' · 기본 모델') : '';
    st.textContent = label + dflt + path;
    st.className = 'astate ' + it.state;
    const btn = r.querySelector('.abtn-apply');
    btn.disabled = it.state === 'error';
    btn.textContent = it.state === 'applied' ? tr('Apply again', '다시 적용') : tr('Apply', '적용');
    const undo = r.querySelector('.abtn-undo');
    undo.disabled = false;
    undo.classList.toggle('hidden', !it.can_undo);
    const cb = r.querySelector('.adefault');
    if (cb && it.default) cb.checked = true;
    const c = r.querySelector('.acmd');
    if (c) {
      c.querySelector('code').textContent = it.command || '';
      c.classList.toggle('hidden', it.state !== 'applied');
    }
    if (e.result && e.result.id === it.id) {
      const m = r.querySelector('.amsg');
      m.textContent = e.result.msg;
      m.classList.toggle('bad', !e.result.ok);
    }
  }
}

// ---------------------------------------------------------------- input (Enter sends, IME-safe)

function autosize() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight + 2, window.innerHeight * 0.4) + 'px';
}

// Up / Down in the input walk back through the requests sent before (this chat's, then the ones sent from this
// window in other chats), like a shell history; Down past the newest brings back what was being typed.
const sentLog = [];
let recall = null; // {list, i, draft} while walking
function recallList() {
  const list = [];
  const add = (t) => { if (t && t.trim()) { const k = list.indexOf(t); if (k >= 0) list.splice(k, 1); list.push(t); } };
  sentLog.forEach(add);
  (S.history || []).forEach((m) => { if (m.role === 'user' && !m.summary && typeof m.content === 'string') add(m.content); });
  S.queue.forEach(add);
  return list;
}
function recallStep(dir) {
  if (!recall) {
    if (dir > 0) return false;
    const list = recallList();
    if (!list.length) return false;
    recall = { list, i: list.length, draft: input.value };
  }
  const i = recall.i + dir;
  if (i < 0) return true;
  if (i >= recall.list.length) {
    input.value = recall.draft;
    recall = null;
  } else {
    recall.i = i;
    input.value = recall.list[i];
  }
  const end = input.value.length;
  input.setSelectionRange(end, end);
  autosize();
  return true;
}

function submit() {
  S.lastSubmit = performance.now();
  const text = input.value.replace(/\s+$/, '');
  input.value = '';
  recall = null;
  autosize();
  if (text.trim()) { const k = sentLog.indexOf(text); if (k >= 0) sentLog.splice(k, 1); sentLog.push(text); }
  if (!text.trim()) {
    if (S.paused) { S.paused = false; pump(); } // Enter on an empty input resumes a paused queue
    return;
  }
  if (S.paused) { S.paused = false; S.queue.unshift(text); } // sent first, then the queue resumes
  else S.queue.push(text);
  pump();
}

// Korean (and other) IME: an Enter that commits a composition must not send half a syllable, and the
// committed text must not reappear after the box is cleared. So while composing, Enter only marks the
// send; it happens right after the composition ends (or when WebKit inserts the line break).
let composing = false, pendingEnter = false, enterShift = false;
function flushEnter() {
  if (pendingEnter) { pendingEnter = false; submit(); }
}
input.addEventListener('compositionstart', () => { composing = true; });
input.addEventListener('compositionend', () => {
  composing = false;
  if (pendingEnter) setTimeout(flushEnter, 0);
});
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.keyCode === 13 || (e.keyCode === 229 && e.code === 'Enter')) {
    enterShift = e.shiftKey || e.altKey || e.ctrlKey;
    if (enterShift) return; // newline
    if (e.isComposing || composing || e.keyCode === 229) {
      pendingEnter = true;
      if (!composing) setTimeout(flushEnter, 0);
      return;
    }
    e.preventDefault();
    submit();
  } else if (e.key === 'Backspace' && !input.value && S.queue.length && (e.metaKey || e.ctrlKey)) {
    S.queue.pop();
    renderQueue();
  } else if ((e.key === 'ArrowUp' || e.key === 'ArrowDown') && !e.shiftKey && !e.altKey && !e.metaKey && !e.ctrlKey &&
    !e.isComposing && !composing && input.selectionStart === input.selectionEnd) {
    // only from the first line (Up) / the last line (Down), so moving the caret in a long text still works
    const up = e.key === 'ArrowUp', v = input.value, at = input.selectionStart;
    const edge = up ? !v.slice(0, at).includes('\n') : !v.slice(at).includes('\n');
    if (edge && recallStep(up ? -1 : 1)) e.preventDefault();
  }
});
input.addEventListener('beforeinput', (e) => {
  if ((e.inputType === 'insertLineBreak' || e.inputType === 'insertParagraph') && !enterShift) {
    e.preventDefault();
    if (performance.now() - (S.lastSubmit || 0) < 150) { pendingEnter = false; return; }
    pendingEnter = false;
    submit();
  }
});
input.addEventListener('keyup', (e) => { if (e.key === 'Enter') enterShift = false; });
input.addEventListener('input', () => { recall = null; autosize(); });

// ---------------------------------------------------------------- saved chats (History)

const EFFORT_VALUES = ['off', 'low', 'high', 'xhigh', 'max'];
function newId() {
  const d = new Date(), p = (n) => String(n).padStart(2, '0');
  const r = Math.random().toString(36).slice(2, 6) || 'x';
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}-${r}`;
}
function fmtDate(ms) {
  if (!ms) return '';
  const d = new Date(ms), today = new Date();
  const time = d.toLocaleTimeString(navigator.language, { hour: '2-digit', minute: '2-digit' });
  if (d.toDateString() === today.toDateString()) return time;
  const opts = { month: 'short', day: 'numeric' };
  if (d.getFullYear() !== today.getFullYear()) opts.year = 'numeric';
  return d.toLocaleDateString(navigator.language, opts) + ' ' + time;
}
// display-only fields on the last reply (the app strips them before a request)
function noteLast(extra) {
  const m = S.history[S.history.length - 1];
  if (m && m.role === 'assistant') Object.assign(m, extra);
}
// written after every finished, stopped or failed turn (atomically, by the app)
function saveChat() {
  if (!S.history.length) return;
  if (!S.chatId) { S.chatId = newId(); S.chatCreated = Date.now(); }
  post({ cmd: 'save_chat', chat: { id: S.chatId, title: S.chatTitle || '', created: S.chatCreated || 0, effort: S.effort,
    ctx: S.ctx, parent: S.parent, messages: S.history } });
}
function openHistory() {
  $('hist-title').textContent = tr('History', '대화 기록');
  $('hist-where').textContent = '~/.micrinf/chats';
  $('hist').classList.remove('hidden');
  post({ cmd: 'chats' });
}
function closeHistory() {
  if ($('hist').classList.contains('hidden')) return;
  $('hist').classList.add('hidden');
  input.focus();
}
function renderHistory(e) {
  if (e.error) notice('⚠ ' + e.error);
  const list = $('hist-list');
  list.innerHTML = '';
  if (!(e.items || []).length) list.append(el('div', 'hist-empty', tr('No saved chats yet.', '저장된 대화가 없습니다.')));
  for (const it of e.items || []) {
    const row = el('div', 'hist-item' + (it.id === S.chatId ? ' current' : ''));
    row.tabIndex = 0;
    row.setAttribute('role', 'button');
    row.title = `${it.title}\n${tr(`${it.messages} messages`, `메시지 ${it.messages}개`)}` + (it.parent ? tr(' · continued from a compacted chat', ' · 요약해서 이어간 대화') : '');
    const del = el('button', null, '✕');
    del.title = tr('Delete this chat', '이 대화 삭제');
    del.onclick = (ev) => {
      ev.stopPropagation();
      confirmBox(tr('Delete this chat?', '이 대화를 삭제할까요?'), it.title || '', [[tr('Cancel', '취소')],
        [tr('Delete', '삭제'), () => {
          post({ cmd: 'delete_chat', id: it.id });
          if (it.id === S.chatId) { S.chatId = null; S.chatCreated = 0; } // the window keeps it until the next save
        }, 'danger']]);
    };
    const openItem = () => { closeHistory(); if (it.id !== S.chatId || !S.history.length) post({ cmd: 'load_chat', id: it.id }); };
    row.append(el('span', 'htitle', (it.parent ? '↪ ' : '') + (it.title || '…')), el('span', 'hdate', fmtDate(it.updated)), del);
    row.onclick = openItem;
    row.onkeydown = (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openItem(); } };
    list.append(row);
  }
}
// the summary that starts a continued chat
function addSummary(m, parentId) {
  const d = el('details', 'summary');
  const sm = el('summary', null, tr('↪ Continued from an earlier chat — summary', '↪ 이전 대화에서 이어짐 — 요약'));
  if (parentId) {
    const b = el('button', null, tr('Open original', '원래 대화 열기'));
    b.onclick = (ev) => { ev.preventDefault(); post({ cmd: 'load_chat', id: parentId }); };
    sm.append(b);
  }
  const body = el('div', 'answer');
  const text = m.content.startsWith('This conversation continues') && m.content.includes('\n\n')
    ? m.content.slice(m.content.indexOf('\n\n') + 2) : m.content;
  body.innerHTML = md(text);
  d.append(sm, body);
  logEl.append(d);
}
function renderStatic(m, parentId) {
  if (m.role === 'user' && m.summary) return addSummary(m, parentId);
  if (m.role === 'user') return addUser(m.content);
  if (m.role !== 'assistant') return;
  const t = {};
  addAssistant(t);
  const g = t.seg;
  g.think = m.reasoning_content || '';
  g.text = m.content || '';
  g.tEnd = 1;
  renderSeg(g);
  const th = m.timing && m.timing.thinking_s;
  g.thinkSum.textContent = th != null ? `thinking (${th.toFixed(1)} s)` : tr('thinking', '생각');
  t.statsEl.textContent = m.stats || '';
  if (t.copyBtn && g.text) t.copyBtn.classList.remove('hidden');
  S.lastAsstEl = t.el;
}
// open a saved chat in the window; the next message sends it whole (the server reads it in once)
function restoreChat(c) {
  newChat(true);
  S.chatId = c.id; S.chatCreated = c.created; S.chatTitle = c.title; S.parent = c.parent || null;
  S.effort = EFFORT_VALUES.includes(c.effort) ? c.effort : S.effort;
  $('effort').value = S.effort;
  S.ctx = c.ctx || 0;
  S.history = c.messages || [];
  for (const m of S.history) renderStatic(m, c.parent);
  divider(tr(`Restored · ${fmtDate(c.updated)} · the next message reads the conversation in again`,
    `불러옴 · ${fmtDate(c.updated)} · 다음 메시지에서 대화를 다시 읽습니다`));
  const last = S.history[S.history.length - 1];
  S.notice = ctxFrac() >= S.levels.notice;
  S.full = !!(last && last.full && ctxFrac() >= S.levels.compact && !autoCompact());
  ctxLine();
  scroller.scrollTop = scroller.scrollHeight;
  tick();
  input.focus();
}

// ---------------------------------------------------------------- context full: Compact / larger context

function maxCtx() {
  return (S.conn && S.conn.status && S.conn.status.max_context) || (S.settings && S.settings.max_context) || 0;
}
function ctxFrac() {
  const m = maxCtx();
  return m ? S.ctx / m : 0;
}
// finish_reason=length because the context ran out (not the max reply tokens)
function contextFull(u) {
  if (!u || u.prompt_tokens == null) return false;
  const used = u.prompt_tokens + (u.completion_tokens || 0), max = maxCtx();
  if (max && used >= max - 2) return true;
  return !!(S.settings && u.completion_tokens != null && u.completion_tokens < S.settings.max_tokens);
}
function autoCompact() { return !S.settings || S.settings.auto_compact !== false; }
function canCompact() { return S.history.some((m) => m.role === 'assistant'); }
// The one line under the input: never blocks; the user can keep chatting. In order: an automatic compaction in
// progress, a passing message (a context change), the context is full (auto-compact off or not possible), 80 % in use.
function ctxLine() {
  const box = $('ctxline');
  box.innerHTML = '';
  const pct = Math.min(100, Math.round(ctxFrac() * 100));
  const grow = [tr('Increase context', '문맥 늘리기'), openContext];
  let text = null, links = [];
  if (S.compacting) text = S.compacting;
  else if (S.flash) text = S.flash;
  else if (S.full) {
    text = S.pending ? tr('The message does not fit in the context', '메시지가 문맥에 들어가지 않습니다') : tr('The context is full', '문맥이 가득 찼습니다');
    links = [[tr('Summarize and continue', '요약하고 계속'), () => startCompact()], grow];
  } else if (S.notice && S.ctx) {
    text = autoCompact() ? tr(`Context ${pct}% used · summarizes automatically soon`, `문맥 ${pct}% 사용 · 곧 자동 요약`)
      : tr(`Context ${pct}% used`, `문맥 ${pct}% 사용`);
    links = [grow, [tr('Summarize now', '지금 요약'), () => startCompact()]];
  }
  box.classList.toggle('hidden', !text);
  box.classList.toggle('full', !!S.full && !S.compacting && !S.flash);
  if (!text) return;
  box.append(document.createTextNode(text));
  for (const [label, fn] of links) {
    const b = el('button', 'link', label);
    b.onclick = () => { fn(); };
    box.append(b);
  }
}
// "Increase context": the context sizes in Settings (a choice applies at once, without restarting the server)
function openContext() {
  if (!$('settings').classList.contains('hidden')) { $('s-ctx-row').scrollIntoView({ block: 'center' }); return; }
  S.settingsSection = 'context';
  openSettings();
}
function resendAfterRestart(st) {
  S.resend = false;
  let line = tr(`Server restarted: ${ctxLabel(st.max_context || 0)} context`, `서버 재시작: 문맥 ${ctxLabel(st.max_context || 0)}`);
  if (st.memory_estimate_bytes) line += tr(` · memory estimate ${gb(st.memory_estimate_bytes)} (server)`, ` · 메모리 예상 ${gb(st.memory_estimate_bytes)} (서버)`);
  divider(line);
  if (S.pending) { S.queue.unshift(S.pending); S.pending = null; return; }
  const last = S.history[S.history.length - 1];
  if (last && last.role === 'user' && !last.summary && !S.busy) startTurn(last.content, true);
}
// Compact: the model summarizes the chat and a new chat continues from the summary (`auto`: before a message that
// would take the chat over 90 %, which is then sent)
function startCompact(auto) {
  if (S.busy) return;
  if (!S.ready) { notice(tr('The server is not ready.', '서버가 준비되지 않았습니다.')); return; }
  if (!canCompact()) { notice(tr('Nothing to compact yet.', '아직 요약할 내용이 없습니다.')); return; }
  S.full = false;
  S.compacting = auto ? tr('Summarizing the chat to continue…', '대화를 요약해 이어갑니다…') : null;
  ctxLine();
  divider(S.compacting || tr('Compacting: the model summarizes this chat…', '요약 중: 모델이 이 대화를 요약합니다…'));
  const t = { id: S.nextId++, text: '', think: '', prompt: '', nThink: 0, nText: 0, t0: now(), compact: true, stamps: [] };
  addAssistant(t);
  t.el.querySelector('.who').textContent = tr('summary', '요약');
  S.busy = t;
  setBusy(true);
  scroller.scrollTop = scroller.scrollHeight;
  post({ cmd: 'compact', id: t.id, messages: S.history, tokens: S.ctx });
  tick();
}
// a held message goes back into the input box (Compact did not happen), so the user can always keep chatting
function returnPending() {
  if (!S.pending) return;
  if (!input.value.trim()) { input.value = S.pending; autosize(); S.pending = null; } else S.full = true;
}
function onCompacted(t, e) {
  t.tEnd = now();
  endTurn(t);
  S.compacting = null;
  if (e.cancelled) {
    t.el.remove();
    divider(tr('Compaction stopped — the chat is unchanged.', '요약을 멈췄습니다 — 대화는 그대로입니다.'));
    returnPending();
    ctxLine();
    return;
  }
  if (e.error) {
    renderTurn(t);
    t.statsEl.textContent = '⚠ ' + e.error;
    t.statsEl.classList.add('err');
    S.lastDone = t.statsEl.textContent;
    returnPending();
    ctxLine();
    return;
  }
  // the original stays saved as it is; a new chat continues from the summary, linked to it
  const from = { id: S.chatId, title: S.chatTitle, n: S.history.length };
  saveChat();
  const pending = S.pending, queue = S.queue.slice(), effort = S.effort;
  newChat(true);
  S.queue = queue;
  S.effort = effort;
  $('effort').value = effort;
  S.parent = from.id;
  S.chatTitle = from.title || '';
  S.history = [{ role: 'user', content: e.content, summary: true }];
  S.ctx = ((e.usage && e.usage.completion_tokens) || 0) + 60;
  addSummary(S.history[0], from.id);
  const f = e.fit || {};
  let line = tr(`Continued from the earlier chat · ${from.n} messages summarized`, `이전 대화에서 이어감 · 메시지 ${from.n}개 요약`);
  if (f.omitted || f.truncated) line += tr(' (shortened to fit the summary request)', ' (요약 요청에 맞게 줄임)');
  divider(line);
  saveChat();
  if (pending) S.queue.unshift(pending);
  ctxLine();
  renderQueue();
  pump();
}

// ---------------------------------------------------------------- buttons and keys

function newChat(quiet) {
  if (S.busy) { post({ cmd: 'stop' }); endTurn(S.busy); saveChat(); } // keeps the message that was being answered
  if (S.hold) { clearTimeout(S.hold); S.hold = null; }
  // a message held for Compact goes back into the input box (not when Compact itself starts the new chat)
  if (!quiet && S.pending && !input.value.trim()) { input.value = S.pending; autosize(); }
  S.history = [];
  S.queue = [];
  S.paused = false;
  S.ctx = 0;
  S.chatId = null; S.chatCreated = 0; S.chatTitle = ''; S.parent = null;
  S.pending = null; S.resend = false; S.lastAsstEl = null;
  S.notice = false; S.full = false; S.compacting = null;
  ctxLine();
  closeHistory();
  S.effort = S.lastEffort || (S.settings && S.settings.effort) || 'off';
  $('effort').value = S.effort;
  S.lastDone = '';
  logEl.innerHTML = '';
  if (S.ready && !quiet) divider(tr('New chat.', '새 대화.'));
  renderQueue();
  tick();
  input.focus();
}

$('send').onclick = () => { submit(); input.focus(); };
$('stop').onclick = () => { stopTurn(); input.focus(); };
$('newchat').onclick = () => newChat();
$('histbtn').onclick = () => ($('hist').classList.contains('hidden') ? openHistory() : closeHistory());
$('effort').onchange = (e) => {
  S.effort = e.target.value; // this chat, and the next ones (remembered by the app)
  S.lastEffort = S.effort;
  post({ cmd: 'set_effort', effort: S.effort });
  input.focus();
};
$('q-stop').onclick = () => post({ cmd: 'quit', action: 'stop', remember: $('q-remember').checked });
$('q-keep').onclick = () => post({ cmd: 'quit', action: 'keep', remember: $('q-remember').checked });
$('gear').onclick = openSettings;
$('q-cancel').onclick = () => { $('modal').classList.add('hidden'); input.focus(); };
$('confirm').addEventListener('mousedown', (e) => { if (e.target === $('confirm')) closeConfirm(true); });
$('modal').addEventListener('mousedown', (e) => {
  if (e.target === $('modal') && !$('q-stop').disabled) { $('modal').classList.add('hidden'); input.focus(); }
});
logEl.addEventListener('click', (e) => {
  const btn = e.target.closest && e.target.closest('button.copy-code');
  if (!btn) return;
  const code = btn.closest('pre') && btn.closest('pre').querySelector('code');
  if (code) copyWithFeedback(btn, code.textContent);
});

document.addEventListener('keydown', (e) => {
  if (!$('confirm').classList.contains('hidden')) {
    if (e.key === 'Escape') { e.preventDefault(); closeConfirm(true); }
    return;
  }
  if (!$('modal').classList.contains('hidden')) {
    if (e.key === 'Escape' && !$('q-stop').disabled) { e.preventDefault(); $('modal').classList.add('hidden'); input.focus(); }
    return;
  }
  if (!$('settings').classList.contains('hidden')) {
    if (e.key === 'Escape' && $('s-search').value) { e.preventDefault(); $('s-search').value = ''; applySearch(); }
    else if (e.key === 'Escape') { e.preventDefault(); requestCloseSettings(); }
    else if (e.metaKey && e.key === ',') { e.preventDefault(); requestCloseSettings(); }
    else if (e.metaKey && e.key === 'f') { e.preventDefault(); $('s-search').focus(); }
    else if (e.metaKey && e.key === 's') { e.preventDefault(); saveSettings(); }
    return;
  }
  if (e.metaKey && e.key === ',') { e.preventDefault(); openSettings(); }
  else if (e.metaKey && !e.shiftKey && !e.altKey && e.key === 'n') { e.preventDefault(); newChat(); }
  else if (e.metaKey && e.key === 'y') { e.preventDefault(); $('hist').classList.contains('hidden') ? openHistory() : closeHistory(); }
  else if (e.metaKey && e.key === '.') { e.preventDefault(); stopTurn(); }
  else if (e.ctrlKey && e.key === 'c' && S.busy && !String(window.getSelection())) { e.preventDefault(); stopTurn(); }
  else if (e.key === 'Escape' && !$('hist').classList.contains('hidden')) { closeHistory(); }
});
document.addEventListener('mousedown', (e) => {
  if (!$('hist').classList.contains('hidden') && !e.target.closest('#hist') && !e.target.closest('#histbtn') &&
    $('confirm').classList.contains('hidden')) closeHistory();
});
document.addEventListener('click', (e) => {
  const a = e.target.closest && e.target.closest('a[href]');
  if (a) { e.preventDefault(); post({ cmd: 'open_url', url: a.getAttribute('href') }); }
});

// Localize the static HTML labels: Korean, or back to the English written in index.html (kept on first change).
const LOCALE_ORIG = new WeakMap();
function loc(node, prop, ko) {
  if (!node) return;
  let o = LOCALE_ORIG.get(node);
  if (!o) { o = {}; LOCALE_ORIG.set(node, o); }
  const get = () => (prop === 'aria-label' ? node.getAttribute(prop) : node[prop]);
  if (!(prop in o)) o[prop] = get();
  const v = KO ? ko : o[prop];
  if (prop === 'aria-label') node.setAttribute(prop, v); else node[prop] = v;
}
const opt = (sel, val) => $(sel).querySelector(`option[value=${val}]`);
function applyLocale() {
  document.documentElement.lang = KO ? 'ko' : 'en';
  loc($('histbtn'), 'textContent', '기록');
  loc($('histbtn'), 'title', '저장된 대화 (⌘Y)');
  loc($('hist-title'), 'textContent', '기록');
  loc($('newchat'), 'textContent', '새 대화');
  loc($('newchat'), 'title', '새 대화 (⌘N)');
  loc($('gear'), 'title', '설정 (⌘,)');
  loc($('gear'), 'aria-label', '설정');
  loc(input, 'placeholder', 'Micrinf에 메시지 보내기 — Enter 전송, Shift+Enter 줄바꿈, ↑ 이전 메시지');
  loc($('effort-label'), 'textContent', '추론');
  loc($('effort'), 'title', '이 대화와 다음 대화의 추론 강도 (괄호 안은 최대 생각 토큰 수)');
  loc($('send'), 'textContent', '전송');
  loc($('send'), 'title', '전송 (Enter)');
  loc($('stop'), 'textContent', '중지');
  loc($('stop'), 'title', '답변 중지 (⌘.)');
  loc($('settings'), 'aria-label', '설정');
  loc($('s-title'), 'textContent', '설정');
  loc($('s-uilang-label'), 'textContent', '언어');
  loc($('s-sec-models'), 'textContent', '모델');
  loc($('s-sec-server'), 'textContent', '서버');
  loc($('s-sec-adv'), 'textContent', '고급');
  loc($('s-sec-about'), 'textContent', '정보');
  loc($('s-tab-models'), 'textContent', '모델');
  loc($('s-tab-server'), 'textContent', '서버');
  loc($('s-tab-replies'), 'textContent', '답변');
  loc($('s-tab-adv'), 'textContent', '고급');
  loc($('s-tab-connect'), 'textContent', '다른 앱 연결');
  loc($('s-tab-about'), 'textContent', '정보');
  loc($('s-search'), 'placeholder', '설정 검색…');
  loc($('s-search'), 'aria-label', '설정 검색');
  loc($('s-legend'), 'innerHTML', '<span class="rtag">재시작</span> 서버를 다시 시작할 때 적용 · <span class="atag">즉시 적용</span> 바로 적용됨 · 나머지: 저장 필요');
  loc($('s-nomatch'), 'textContent', '일치하는 설정이 없습니다.');
  document.querySelectorAll('#settings .rtag').forEach((t) => loc(t, 'textContent', '재시작'));
  document.querySelectorAll('#settings .atag').forEach((t) => loc(t, 'textContent', '즉시 적용'));
  loc($('s-kv-label'), 'textContent', 'KV 캐시');
  loc(opt('s-kv', 'int8'), 'textContent', 'int8 (문맥 메모리 절반)');
  loc(opt('s-kv', 'f16'), 'textContent', 'f16 (비트 동일 기준)');
  loc($('s-port-label'), 'textContent', '포트');
  loc($('s-key-label'), 'textContent', 'API 키');
  loc($('s-key'), 'placeholder', '없음 (인증 안 함)');
  loc($('s-quit-label'), 'textContent', '앱 종료 시');
  loc(opt('s-quit', 'ask'), 'textContent', '서버 정지 여부 묻기');
  loc(opt('s-quit', 'keep'), 'textContent', '서버 계속 실행');
  loc(opt('s-quit', 'stop'), 'textContent', '서버 함께 정지');
  loc($('s-menubar-label'), 'textContent', '메뉴 막대');
  loc($('s-menubar-text'), 'innerHTML', '터미널에서 서버를 시작할 때도 상태 아이콘 표시 (<code>micrinf start</code>)');
  loc($('s-quick-label'), 'textContent', '빠른 실행');
  loc($('s-qa-label'), 'textContent', '빠른 실행 버튼');
  loc($('s-quick-text'), 'textContent', '단축키로 열기');
  loc($('s-quick-default'), 'textContent', '기본값');
  loc($('s-updates-label'), 'textContent', '업데이트');
  loc($('s-updates-text'), 'textContent', '하루에 한 번 새 버전 확인');
  loc($('s-sec-replies'), 'textContent', '답변');
  loc($('s-effort-label'), 'textContent', '기본 추론 강도');
  loc(opt('s-effort', 'off'), 'textContent', 'off (추천)');
  loc($('s-samp-label'), 'textContent', '생성 방식');
  loc(opt('s-samp', 'auto'), 'textContent', '자동');
  loc(opt('s-samp', 'greedy'), 'textContent', '그리디');
  loc(opt('s-samp', 'manual'), 'textContent', '사용자 지정');
  loc($('s-force-label'), 'textContent', '외부 API');
  loc($('s-force-text'), 'textContent', '요청의 샘플링 설정을 무시하고 그리디로 생성');
  loc($('s-custom-label'), 'textContent', '사용자 지정 샘플링');
  loc($('s-custom-help'), 'textContent', '답변 탭에서 사용자 지정을 선택하면 아래 값을 조절할 수 있습니다.');
  loc($('s-maxtok-label'), 'textContent', '최대 답변 토큰');
  loc($('s-connect-h'), 'textContent', '다른 앱 연결');
  loc($('s-cancel'), 'textContent', '닫기');
  loc($('s-save'), 'textContent', '저장');
  loc($('s-revert'), 'textContent', '되돌리기');
  loc($('q-remember-text'), 'textContent', '선택 기억하기 (설정에서 변경 가능)');
  loc($('q-cancel'), 'textContent', '취소');
  loc($('q-keep'), 'textContent', '계속 실행');
  loc($('q-stop'), 'textContent', '서버 정지 후 종료');
  document.querySelectorAll('#s-uilang button').forEach((b) => {
    b.setAttribute('aria-pressed', String((b.dataset.lang === 'ko') === KO));
  });
}

// Settings › Language (top right): '' = this Mac's language, 'ko' or 'en'. Applies at once and is remembered
// (`set_ui_lang`, no Save needed); an open Settings page is re-rendered keeping the values being edited.
function setUiLang(lang, save) {
  const ko = lang === 'ko' ? true : lang === 'en' ? false : SYS_KO;
  if (save) {
    post({ cmd: 'set_ui_lang', lang });
    if (SET.saved) SET.saved.ui_lang = lang;
    if (S.settings) S.settings.ui_lang = lang;
  }
  if (ko === KO && LOCALE_ORIG.has($('s-title'))) { applyLocale(); return; }
  KO = ko;
  applyLocale();
  if (SET.data && !$('settings').classList.contains('hidden')) rerenderSettings();
  renderSrv();
  ctxLine();
  renderQueue();
  tick();
}
function rerenderSettings(discard) {
  const scroll = $('s-inner').scrollTop;
  const vals = discard ? [] : [...document.querySelectorAll('#settings input, #settings select')].map((x) => [x, x.value, x.checked]);
  const actions = readActions(), shortcut = $('s-quick').checked ? SHORTCUT.value : ''; // before the form is filled again
  const search = $('s-search').value;
  if (SET.plan) SET.data.plan = SET.plan;
  SET.data.settings = SET.saved; // (the saved copy may be newer than the data the page was opened with)
  $('s-ctx-opts').textContent = ''; // rebuilt with the new language (a choice there applies at once: nothing to keep)
  showSettings(SET.data);
  for (const [x, v, c] of vals) {
    if (!x.isConnected) continue;
    if (x.type === 'checkbox' || x.type === 'radio') x.checked = c; else x.value = v;
  }
  if (!discard) { fillShortcut(shortcut); fillActions(actions); }
  $('s-search').value = search;
  applySearch();
  settingsChanged();
  $('s-inner').scrollTop = scroll;
}
document.querySelectorAll('#s-uilang button').forEach((b) => {
  b.onclick = () => setUiLang(b.dataset.lang, true);
});

applyLocale();
autosize();
tick();
post({ cmd: 'init' });
