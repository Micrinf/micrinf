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
// A model by name, as the server's table does it: "Qwen4-35B-A3B-3.8bit"; a model folder without a family: its label alone.
// (`label`, the bits, is what the server's status is compared with.)
// whether the server runs (or loads) the published model `m`: two families may have the same bits
const isLoaded = (m) => !!(m && S.conn && (S.conn.state === 'ready' || S.conn.state === 'loading')
  && S.conn.model_label === m.label && (!m.family || !S.conn.model_family || S.conn.model_family === m.family));
const modelName = (m) => (m && m.family ? `${m.family}-${String(m.label).replace('-bit', 'bit')}` : (m && m.label) || '');
const post = (o) => window.ipc.postMessage(JSON.stringify(o));
const now = () => performance.now() / 1000;

const S = {
  ready: false,        // the server answers and the model is loaded
  conn: null,          // last connection event
  history: [],         // OpenAI messages: {role, content[, reasoning_content]}; a user message may have images: [{mime, data, w, h}]
  queue: [],           // messages waiting for their turn: the text, or {text, images} (images.js)
  draft: [],           // the images under the input, not sent yet
  encoding: 0,         // images being prepared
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
// (a handful of new tokens take a fixed time, not a rate: no figure for them)
const PREFILL_RATE_MIN = 16;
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
  // (a link is never made clickable: its text and its whole address are plain, selectable text)
  t = t.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, text, url) => {
    links.push(`${emph(text)} <span class="url">(${url})</span>`);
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

