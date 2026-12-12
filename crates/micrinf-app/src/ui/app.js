'use strict';
// Micrinf chat page. The conversation, the queue and the live stats live here; the app process streams
// replies (window.micrinf receives batches of events) and attaches to / starts the server.

const $ = (id) => document.getElementById(id);
// UI language: Korean when the system's preferred language is Korean, else English (only the newer screens —
// first run, server start/stop, Connect, notices — are translated so far)
const KO = /^ko\b/i.test(navigator.language || '');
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
  effort: 'off',        // this chat's effort (New chat resets it to the default)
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

function fmtText(t) {
  t = esc(t);
  t = t.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2">$1</a>');
  t = t.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>').replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
  t = t.replace(/(^|[^*\w])\*([^*\s](?:[^*\n]*[^*\s])?)\*(?![*\w])/g, '$1<em>$2</em>');
  t = t.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  return t;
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
function md(src) {
  const lines = src.split('\n');
  let html = '', i = 0, m;
  const row = (s) => s.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if ((m = l.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/))) {
      const fence = m[1], lang = m[2], buf = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence)) buf.push(lines[i++]);
      i++; // closing fence (absent while streaming)
      html += `<pre>${lang ? `<span class="lang">${esc(lang)}</span>` : ''}<code>${esc(buf.join('\n'))}</code></pre>`;
      continue;
    }
    if (!l.trim()) { i++; continue; }
    if ((m = l.match(/^\s*(#{1,6})\s+(.*)$/))) {
      const n = Math.min(m[1].length, 4);
      html += `<h${n}>${inline(m[2])}</h${n}>`;
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { html += '<hr>'; i++; continue; }
    if (/^\s*>/.test(l)) {
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
      html += '<blockquote>' + md(buf.join('\n')) + '</blockquote>';
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const head = row(l), rows = [];
      i += 2;
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(row(lines[i++]));
      html += '<table><thead><tr>' + head.map((c) => `<th>${inline(c)}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map((r) => '<tr>' + r.map((c) => `<td>${inline(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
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
      html += `<${tag}${ordered && start !== 1 ? ` start="${start}"` : ''}>` +
        items.map((t) => '<li>' + t.split('\n').map(inline).join('<br>') + '</li>').join('') + `</${tag}>`;
      continue;
    }
    const buf = [l];
    i++;
    while (i < lines.length && lines[i].trim() && !BLOCK_START.test(lines[i])) buf.push(lines[i++]);
    html += '<p>' + buf.map(inline).join('<br>') + '</p>';
  }
  return html;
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
  t.statsEl = el('div', 'stats');
  t.el.append(el('div', 'who', 'micrinf'), t.body, t.statsEl);
  newSeg(t);
  logEl.append(t.el);
}
// the turn's thinking and text
function newSeg(t) {
  const g = { think: '', text: '', nThink: 0, autoOpen: false, userToggled: false, t0: now() };
  g.thinkEl = el('details', 'think hidden');
  g.thinkSum = el('summary', null, 'thinking');
  g.thinkText = el('div', 'thinktext');
  g.thinkEl.append(g.thinkSum, g.thinkText);
  g.thinkEl.addEventListener('toggle', () => { if (g.thinkEl.open !== g.autoOpen) g.userToggled = true; });
  g.answerEl = el('div', 'answer');
  t.body.append(g.thinkEl, g.answerEl);
  t.seg = g;
}
function divider(text, cls) {
  const d = el('div', 'divider' + (cls ? ' ' + cls : ''), text);
  logEl.append(d);
  return d;
}

function renderSeg(g) {
  if (g.think) {
    g.thinkEl.classList.remove('hidden');
    g.thinkText.textContent = g.think;
    const end = g.tAnswer || g.tEnd || now();
    g.thinkSum.textContent = `thinking (${g.nThink} tok · ${secs(end - g.tFirst)})`;
    // expanded while the model reasons, collapsed once the answer starts, unless toggled by hand
    if (!g.userToggled) {
      const open = !g.tAnswer && !g.tEnd;
      g.autoOpen = open;
      if (g.thinkEl.open !== open) g.thinkEl.open = open;
    }
  }
  g.answerEl.innerHTML = md(g.text);
  g.answerEl.classList.toggle('hidden', !g.text);
}
function renderTurn(t) {
  const bottom = atBottom();
  renderSeg(t.seg);
  follow(bottom);
}

// ---------------------------------------------------------------- status line

function liveLine() {
  const t = S.busy;
  if (!t) return S.lastDone;
  const tn = now();
  if (t.stopping) return `⏹ interrupted at ${secs(tn - t.t0)} · ${t.nThink + t.nText} tok — stopping…`;
  const g = t.seg;
  if (!g.tFirst) return `⏳ prefill · ${secs(tn - g.t0)}`;
  if (!g.tAnswer) return `💭 thinking · ${secs(tn - g.tFirst)} · ${g.nThink} tok · ${rate(g.nThink, tn - g.tFirst)}`;
  return `✍ answering · ${secs(tn - g.tAnswer)} · ${g.nText} tok · ${rate(g.nText, tn - g.tAnswer)}`;
}
function doneLine(t, usage) {
  const total = t.tEnd - t.t0;
  const parts = [`✓ ${secs(total)}`];
  const seg = [];
  if (t.nThink) seg.push(`thinking ${t.nThink} tok (${secs((t.tAnswer || t.tEnd) - t.tFirst)})`);
  if (t.nText) seg.push(`answer ${t.nText} tok (${secs(t.tEnd - t.tAnswer)})`);
  if (seg.length) parts.push(seg.join(' + '));
  const prefill = (t.tFirst || t.tEnd) - t.t0;
  let pf = `prefill ${secs(prefill)}`;
  if (usage && usage.prompt_tokens != null) {
    const cached = (usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
    pf += ` (${usage.prompt_tokens - cached} new tok)`;
  }
  parts.push(pf);
  const n = usage && usage.completion_tokens != null ? usage.completion_tokens : t.nThink + t.nText;
  if (t.tFirst) parts.push(rate(n, t.tEnd - t.tFirst));
  return parts.join(' · ');
}
function serverLine() {
  const c = S.conn;
  if (!c) return '';
  if (c.state === 'ready' && c.status) {
    const st = c.status, bits = ['● ready'];
    if (c.model_label) bits.push(c.model_label);
    const max = st.max_context || 0;
    const pct = max ? Math.round((S.ctx / max) * 100) : 0;
    bits.push(`ctx ${kfmt(S.ctx)}/${kfmt(max)}` + (pct >= 50 ? ` (${pct}%)` : ''));
    if (st.memory_bytes) bits.push(gb(st.memory_bytes));
    // other clients' requests answered at the same time (this reply is slower meanwhile)
    const others = (st.active || []).filter((r) => r.client !== 'app').length;
    if (others) bits.push(tr(`${others} other request${others > 1 ? 's' : ''}`, `다른 요청 ${others}개`));
    if (st.queued) bits.push(`${st.queued} waiting on server`);
    if (st.one_at_a_time) bits.push(tr('one at a time (SSD)', '한 번에 하나씩 (SSD)'));
    return bits.join(' · ');
  }
  if (c.state === 'loading') return `◌ loading the model · ${secs(c.elapsed || 0)}`;
  if (c.state === 'starting') return `◌ starting the server · ${secs(c.elapsed || 0)}`;
  if (c.state === 'error') return `✕ ${c.title || 'error'}`;
  if (c.state === 'setup') return '◌ model folder needed';
  if (c.state === 'stopped') return '○ server stopped';
  if (c.state === 'stopping') return '◌ stopping the server…';
  return '◌ connecting…';
}
function pillState() {
  const c = S.conn;
  if (!c) return ['wait', 'connecting'];
  if (c.state === 'ready') return S.busy || (c.status && c.status.busy) ? ['busy', 'generating'] : ['ok', 'ready'];
  if (c.state === 'loading') return ['wait', `loading ${secs(c.elapsed || 0)}`];
  if (c.state === 'starting' || c.state === 'checking') return ['wait', 'starting'];
  if (c.state === 'stopping') return ['wait', 'stopping'];
  if (c.state === 'downloading') return ['wait', tr('downloading', '다운로드 중')];
  if (c.state === 'setup') return ['off', tr('no model', '모델 없음')];
  if (c.state === 'stopped') return ['off', tr('stopped', '정지됨')];
  return ['err', 'error'];
}
function tick() {
  $('live').textContent = liveLine();
  $('server').textContent = serverLine();
  $('server').classList.toggle('warn', !!(S.conn && S.conn.state === 'ready') && ctxFrac() >= 0.9);
  const [cls, text] = pillState();
  const p = $('pill');
  p.className = 'pill ' + cls;
  p.textContent = text;
  renderSrv();
}
setInterval(() => { if (S.busy) { tick(); const g = S.busy.seg; if (g.think && !g.tAnswer && !g.tEnd) renderSegHeader(g); } }, 200);
function renderSegHeader(g) {
  g.thinkSum.textContent = `thinking (${g.nThink} tok · ${secs(now() - g.tFirst)})`;
}

// ---------------------------------------------------------------- queue

function renderQueue() {
  const q = $('queue');
  q.innerHTML = '';
  if (!S.queue.length) { q.classList.add('hidden'); return; }
  q.classList.remove('hidden');
  let head = `⧗ queued (${S.queue.length})`;
  if (S.paused) head += ' · paused after an error · Enter resumes';
  else if (!S.ready) head += ' · sent when the model is ready';
  else if (S.hold) head += ' · continues in a moment';
  else head += ' · sent after the current reply';
  const h = el('div', 'qhead', head + ' ');
  const clear = el('button', null, 'clear');
  clear.onclick = () => { S.queue = []; renderQueue(); input.focus(); };
  h.append(clear);
  q.append(h);
  S.queue.slice(0, 5).forEach((text, i) => {
    const row = el('div', 'qitem');
    const x = el('button', null, '✕');
    x.title = 'Remove from the queue';
    x.onclick = () => { S.queue.splice(i, 1); renderQueue(); input.focus(); };
    row.append(el('span', null, `${i + 1}.`), el('span', 'qtext', text.replace(/\s+/g, ' ')), x);
    q.append(row);
  });
  if (S.queue.length > 5) q.append(el('div', 'qitem', `… +${S.queue.length - 5} more`));
}

function pump() {
  renderQueue();
  if (S.busy || !S.ready || S.paused || S.hold || S.ctxChanging || !S.queue.length) return;
  startTurn(S.queue.shift());
  renderQueue();
}

// ---------------------------------------------------------------- turns

function startTurn(text, resend) {
  const t = { id: S.nextId++, text: '', think: '', prompt: text, nThink: 0, nText: 0, t0: now(), autoOpen: false };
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
      S.effort = e.effort || 'off';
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
    case 'conn': return onConn(e);
    case 'open_settings':
      S.settingsSection = e.section || null;
      if ($('settings').classList.contains('hidden')) openSettings();
      else if (e.section) $('s-connect-h').scrollIntoView({ block: 'start' });
      return;
    case 'download': return onDownload(e);
    case 'update':
      if (e.show) S.updateHidden = null;
      return renderUpdate(e.update);
    case 'connect': return renderConnect(e.snippets);
    case 'connect_status': return renderConnectStatus(e);
    case 'confirm_quit':
      $('modal').classList.remove('hidden');
      $('q-stop').focus();
      return;
    case 'stopping':
      document.querySelector('.dialog-title').textContent = 'Stopping the server…';
      document.querySelectorAll('.dialog-buttons button').forEach((b) => { b.disabled = true; });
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
      if (!t.tFirst) t.tFirst = now();
      if (!g.tFirst) g.tFirst = now();
      g.think += e.t;
      g.nThink++;
      t.nThink++;
      t.dirty = true;
      break;
    case 'text':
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
        noteLast({ stats: line, finish: e.finish || null });
        if (full) noteLast({ full: true });
        saveChat();
        const n = e.usage && e.usage.completion_tokens != null ? e.usage.completion_tokens : t.seg.nThink + (t.seg.nText || 0);
        const g = t.seg;
        if (g.tFirst && g.tEnd > g.tFirst) post({ cmd: 'last_reply', rate: rate(n, g.tEnd - g.tFirst) });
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
const BTN_LOG = ['Open server log', () => post({ cmd: 'open_log' })];
const BTN_PICK = ['Choose model folder…', () => post({ cmd: 'pick_model' })];
const BTN_RETRY = ['Retry', () => post({ cmd: 'retry' }), 'primary'];

function onConn(c) {
  S.conn = c;
  if (!$('settings').classList.contains('hidden')) renderStats();
  const wasReady = S.ready;
  S.ready = c.state === 'ready';
  if (c.status && c.status.model_id) {
    $('model').textContent = c.status.model_id + (c.model_label ? ' · ' + c.model_label : '') +
      (c.status.engine === 'fake' ? ' · fake engine' : '');
  }
  switch (c.state) {
    case 'ready':
      if (!dlPanel()) $('panel').classList.add('hidden');
      if (!wasReady) {
        if (!logEl.children.length) divider('Ready. Ask anything — 한국어로도 물어보세요.');
        if (S.resend) resendAfterRestart(c.status || {});
        pump();
        input.focus();
      }
      break;
    case 'checking':
      panel('Connecting…', c.text, null, []);
      break;
    case 'setup':
      if (c.models) S.setup = c;
      if (!S.dl || S.dl.state !== 'running') setupPanel();
      break;
    case 'downloading':
      break;
    case 'starting':
      panel('Starting the server', `model ${c.model || ''}${c.note ? '\n' + c.note : ''}\n${secs(c.elapsed || 0)}`, c.log, [BTN_LOG]);
      break;
    case 'loading':
      if (dlPanel()) break;
      panel('Loading the model',
        `About 23 GB is read into memory; the first start also builds a small cache.\n${secs(c.elapsed || 0)}`,
        c.log, [BTN_LOG]);
      break;
    case 'stopping':
      panel('Stopping the server…', 'The model is being unloaded.', null, []);
      break;
    case 'stopped':
      panel(tr('The server is stopped', '서버가 정지되었습니다'),
        tr('The model is unloaded. Start it again here or from the Micrinf menu bar item.', '모델을 내렸습니다. 여기나 메뉴 막대의 Micrinf 아이콘에서 다시 시작할 수 있습니다.'), null,
        [[tr('Start server', '서버 시작'), () => post({ cmd: 'start_server' }), 'primary'], BTN_LOG]);
      break;
    case 'error':
      panel(c.title || 'Error', c.text, c.log, c.can_pick ? [BTN_RETRY, BTN_PICK, BTN_LOG] : [BTN_RETRY, BTN_LOG]);
      scroller.scrollTop = scroller.scrollHeight;
      break;
  }
  renderQueue();
}

// ---------------------------------------------------------------- dialogs

function confirmBox(title, text, buttons) {
  $('c-title').textContent = title;
  $('c-text').textContent = text;
  const b = $('c-buttons');
  b.innerHTML = '';
  for (const [label, fn, cls] of buttons) {
    const bt = el('button', cls || null, label);
    bt.onclick = () => { $('confirm').classList.add('hidden'); if (fn) fn(); };
    b.append(bt);
  }
  $('confirm').classList.remove('hidden');
}

// ---------------------------------------------------------------- settings page

const FIELD_LABEL = { model_dir: 'model folder', max_context: 'context size', kv_cache: 'KV cache', port: 'port', api_key: 'API key', max_concurrency: 'requests at once', kv_tier: 'beyond memory (SSD)' };
const SET = { data: null, saved: null, plan: null };

function openSettings() {
  post({ cmd: 'get_settings' });
}
function closeSettings() {
  $('settings').classList.add('hidden');
  input.focus();
}
function radio(name) {
  const r = document.querySelector(`input[name=${name}]:checked`);
  return r ? r.value : null;
}
function showSettings(d) {
  SET.data = d;
  SET.saved = d.settings;
  const s = d.settings;
  $('s-models-label').textContent = tr('Model', '모델');
  renderModels($('s-models'), d.models, { onPick: chooseModel });
  $('s-model').value = s.model_dir || '';
  $('s-model').placeholder = d.model_dir_effective || '~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac';
  $('s-ctx-label').textContent = tr('Context size', '문맥 크기');
  if (!S.ctxChanging) ctxStatus('');
  renderCtxOptions(d.plan, 'open');
  $('s-kv').value = s.kv_cache;
  $('s-conc').value = String(s.max_concurrency || 4);
  $('s-conc-label').textContent = tr('Requests at once', '동시 요청');
  $('s-conc-hint').textContent = tr('The app, Claude Code and Zed are answered at the same time, up to this many; the rest wait. This app\'s chat goes first, and each answer is slower while several run. 1: one at a time.',
    '앱·Claude Code·Zed의 요청을 이 개수까지 동시에 답하고, 나머지는 기다립니다. 이 앱의 채팅이 먼저이며, 여러 개가 함께 돌면 각 답변은 느려집니다. 1: 한 번에 하나씩.');
  $('s-tier').checked = !!s.kv_tier;
  $('s-tier').onchange = () => requestEstimate();
  $('s-tier-label').textContent = tr('Beyond memory (SSD)', '메모리 초과 (SSD)');
  $('s-tier-text').textContent = tr('Contexts larger than memory, with the KV on the SSD (experimental)', '메모리보다 큰 문맥: KV를 SSD에 둠 (실험적)');
  $('s-tier-hint').textContent = tr('Used only for sizes that do not fit in memory (512K, 1M, custom). Other requests still run side by side; a conversation that is beyond memory runs alone (the others wait for it) and keeps up to ~5.7 GB (512K) or ~11 GB (1M) on the SSD, deleted when it ends; reading a full 512K prompt takes ~20 minutes (1M: ~50), then answers come at ~20 tokens/s and follow-up questions start within seconds. Each answer token looks at the parts of the document held in memory (about half at 512K), so results can differ slightly from a Mac with enough memory. Off by default.',
    '메모리에 맞지 않는 크기(512K, 1M, 직접 입력)에만 쓰입니다. 다른 요청은 그대로 함께 처리되고, 메모리를 넘는 대화는 혼자 처리되며(다른 요청은 기다림) SSD에 최대 약 5.7 GB(512K)·11 GB(1M)를 쓰며 대화가 끝나면 지웁니다. 512K 프롬프트를 처음 읽는 데 약 20분(1M: 약 50분)이 걸리고, 그 뒤 답변은 약 20 tok/s, 이어지는 질문은 몇 초 안에 시작합니다. 답변은 메모리에 있는 문서 부분(512K에서 약 절반)을 보고 만들므로 메모리가 충분한 Mac과 결과가 조금 다를 수 있습니다. 기본은 꺼짐.');
  $('s-port').value = s.port;
  $('s-key').value = s.api_key || '';
  $('s-quit').value = s.on_quit;
  $('s-menubar').checked = s.menubar_with_cli !== false;
  $('s-port-hint').textContent = d.server_port ? tr(`The running server listens on port ${d.server_port}. Default 8484.`, `실행 중인 서버의 포트: ${d.server_port} (기본 8484)`) : tr('Default 8484.', '기본 8484');
  $('s-effort').value = s.effort;
  document.querySelectorAll('input[name=s-samp]').forEach((r) => { r.checked = r.value === s.sampling.mode; });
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
  settingsChanged();
  renderEstimate(d.estimate);
  requestEstimate(); // the running server's own figures for the context sizes
  const pending = (d.restart_pending || []).map((f) => FIELD_LABEL[f] || f);
  setMsg(pending.length ? `The running server differs from: ${pending.join(', ')}. Save to restart it with these settings.` : '', false);
  renderConnect(d.connect);
  renderStats();
  $('s-about').textContent = tr('Qwen4 35B-A3B on this Mac · text only: images, photos and files are not supported.',
    'Qwen4 35B-A3B (이 Mac에서 실행) · 텍스트 전용: 이미지·사진·파일은 지원하지 않습니다.');
  $('settings').classList.remove('hidden');
  if (S.settingsSection === 'connect') { S.settingsSection = null; $('s-connect-h').scrollIntoView({ block: 'start' }); }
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
function reqLine(r) {
  const pick = (m, k) => (m[k] ? tr(m[k][0], m[k][1]) : k);
  let what = pick(REQ_STATE, r.state);
  if (r.state === 'prefill' && r.prompt_tokens) {
    what += ` ${Math.floor((r.read_tokens / r.prompt_tokens) * 100)}% / ${kfmt(r.prompt_tokens)}`;
  } else if (r.state === 'decode') {
    what += ` · ${r.gen_tokens} tok` + (r.tok_s != null ? `, ${r.tok_s.toFixed(1)} tok/s` : '');
  }
  return `${pick(REQ_CLIENT, r.client)}: ${what}` + (r.priority ? ` · ${pick(REQ_PRIO, r.priority)}` : '');
}
// the server's figures at the bottom of the settings (from /engine/v1/status, polled every 2 s while ready)
function renderStats() {
  const c = S.conn, st = c && c.state === 'ready' && c.status;
  const box = $('s-stats');
  box.textContent = '';
  if (!st) return;
  const n = (x) => Math.round(x || 0).toLocaleString('en-US');
  const bits = [];
  const l = st.last;
  if (l) bits.push(`last answer ${n(l.gen_tokens)} tok at ${(l.decode_tok_s || 0).toFixed(1)} tok/s · prefill ${n(l.prefill_tokens)} tok at ${n(l.prefill_tok_s)} tok/s · ${n(l.reused_tokens)} reused from cache`);
  if (st.max_context) bits.push(`context ${kfmt(st.live_tokens || 0)} / ${kfmt(st.max_context)}`);
  if (st.memory_bytes) bits.push(`memory ${gb(st.memory_bytes)}` + (st.resident_bytes ? ` (resident ${gb(st.resident_bytes)})` : ''));
  if (st.thermal_state) bits.push(`thermal ${st.thermal_state}`);
  box.append(el('div', null, bits.join(' · ')));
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
  if (!reqs.length && !st.queued) return;
  const slots = (st.sequences || []).length;
  const count = slots ? `${reqs.length}/${slots}` : String(reqs.length);
  let head = tr(`requests ${count}`, `처리 중인 요청 ${count}`);
  if (st.queued) head += tr(` · ${st.queued} waiting`, ` · ${st.queued}개 대기`);
  box.append(el('div', 'reqs-head', head));
  for (const r of reqs) box.append(el('div', 'req', reqLine(r)));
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
  s.model_dir = $('s-model').value.trim() || null;
  // max_context is not part of the form: a choice applies at once (setContext)
  s.kv_cache = $('s-kv').value;
  s.max_concurrency = Number($('s-conc').value);
  s.kv_tier = $('s-tier').checked;
  s.port = n('s-port', 'port', true);
  s.api_key = $('s-key').value.trim();
  s.on_quit = $('s-quit').value;
  s.menubar_with_cli = $('s-menubar').checked;
  s.effort = $('s-effort').value;
  s.sampling.mode = radio('s-samp') || 'auto';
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
function settingsChanged() {
  const manual = radio('s-samp') === 'manual';
  $('s-manual').classList.toggle('disabled', !manual);
  $('s-manual').querySelectorAll('input').forEach((i) => { i.disabled = !manual; });
  if (!SET.saved) return;
  const { s } = buildSettings();
  // mark changed restart fields
  for (const f of SET.data.restart_fields) {
    const row = document.querySelector(`#settings .row[data-field="${f}"]`);
    if (row) row.classList.toggle('changed', JSON.stringify(s[f]) !== JSON.stringify(SET.saved[f]));
  }
  const changed = SET.data.restart_fields.filter((f) => JSON.stringify(s[f]) !== JSON.stringify(SET.saved[f]));
  if (changed.length) setMsg(`Changing ${changed.map((f) => FIELD_LABEL[f] || f).join(', ')} restarts the server (after you confirm).`, false);
}
function renderEstimate(e) {
  const box = $('s-mem');
  if (!e) { box.textContent = ''; return; }
  const parts = [`Estimate with these settings: ${gb(e.total_bytes)} (GPU ${gb(e.gpu_bytes)})`];
  if (e.physical_bytes) parts[0] += ` of ${Math.round(e.physical_bytes / (1 << 30))} GB`;
  const st = S.conn && S.conn.status;
  if (st && S.conn.state === 'ready') {
    if (st.engine === 'fake') parts.push(`server now: fake engine, ${kfmt(st.max_context)} tokens`);
    else {
      let t = `server now: ${kfmt(st.max_context)} tokens`;
      if (st.memory_estimate_bytes) t += `, estimate ${gb(st.memory_estimate_bytes)}`;
      if (st.memory_bytes) t += `, using ${gb(st.memory_bytes)}`;
      parts.push(t);
    }
  }
  if (e.fits === false) parts.push(tr(`too large for this Mac: at most ${ctxLabel(e.max_fits || 0)}`,
    `이 Mac에는 너무 큽니다: 최대 ${ctxLabel(e.max_fits || 0)}`));
  box.textContent = parts.join(' · ');
  const tight = !!(e.physical_bytes && e.total_bytes > e.physical_bytes - 6e9);
  box.classList.toggle('err', tight || e.fits === false);
  if (tight) box.textContent += ' — leaves little memory for other apps';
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
  const L = ctxLabel(e.max_context);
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
  ctxLine();
  if (!S.history.length && !S.busy) { S.effort = e.settings.effort; $('effort').value = S.effort; }
  const restart = (e.restart || []).map((f) => FIELD_LABEL[f] || f);
  if (!restart.length) { setMsg('Saved.', false); closeSettings(); return; }
  if (!e.can_restart) {
    setMsg(`Saved. Restart the server to apply: ${restart.join(', ')}.`, false);
    return;
  }
  let text = `The server runs with a different ${restart.join(', ')}. Restarting unloads the model and loads it again ` +
    '(the conversation stays; the reply in progress is stopped).';
  if (!e.started_by_app) text += '\n\nThis server was started outside the app (micrinf start, the TUI or another client): restarting it affects every client.';
  confirmBox('Restart the server now?', text, [
    ['Later', () => setMsg(`Saved. Restart the server to apply: ${restart.join(', ')}.`, false)],
    ['Restart now', () => { if (S.busy) stopTurn(); post({ cmd: 'restart_server' }); closeSettings(); }, 'primary'],
  ]);
}
// The model table (Settings > Model, and the first run's choice): by bits, name (+ tags), memory at 64K, size on disk,
// state; the note of the hovered (else the selected, else the recommended) model under it. `opts.sel`: the highlighted
// repo (else the selected model); `opts.onPick(m)` on a click. A model not published yet (and not on this Mac) is
// shown as coming soon and cannot be clicked.
function renderModels(box, models, opts) {
  box.innerHTML = '';
  const loaded = S.conn && (S.conn.state === 'ready' || S.conn.state === 'loading') && S.conn.model_label;
  const list = models || [];
  const rec = (list.find((m) => m.recommended) || list[0] || {}).repo;
  const isSel = (m) => (opts.sel ? m.repo === opts.sel : m.selected);
  const sorted = [...list].sort((a, b) => parseFloat(a.label) - parseFloat(b.label));
  const table = el('div', 'model-table');
  const head = el('div', 'model-row model-headrow');
  head.append(el('span'), el('span', null, tr('Model', '모델')), el('span', 'num', tr('Memory (64K)', '메모리 (64K)')),
    el('span', 'num', tr('On disk', '용량')), el('span', 'num', tr('State', '상태')));
  table.append(head);
  const hint = el('div', 'model-hint');
  const noteOf = (m) => `${m.label} · ${tr(m.note[0], m.note[1])}`;
  const base = sorted.find(isSel) || sorted.find((m) => m.repo === rec) || sorted[0];
  if (base) hint.textContent = noteOf(base);
  for (const m of sorted) {
    const soon = m.available === false && !m.downloaded;
    const b = el('button', 'model-row model' + (isSel(m) && !soon ? ' sel' : '') + (soon ? ' soon' : ''));
    const inUse = loaded === m.label;
    const state = inUse ? tr('in use', '사용 중')
      : m.downloaded ? (m.selected ? tr('selected', '선택됨') : tr('downloaded', '받음'))
        : m.partial_bytes > 1e8 ? tr(`${gbs(m.partial_bytes)} downloaded`, `${gbs(m.partial_bytes)} 받음`) : tr('not downloaded', '받지 않음');
    const name = el('span', 'model-name');
    name.append(el('b', null, m.label));
    if (m.repo === rec) name.append(el('span', 'tag tag-rec', tr('recommended', '추천')));
    if (m.memory_gb > 25) name.append(el('span', 'tag', tr('48 GB+ Mac', '48 GB 이상 Mac')));
    const st = soon ? el('span', 'num state') : el('span', 'num state' + (inUse || m.downloaded ? ' ok' : ''), state);
    if (soon) st.append(el('span', 'tag', tr('coming soon', '곧 공개')));
    b.append(el('span', 'radio'), name, el('span', 'num', m.memory_gb ? `${m.memory_gb} GB` : '—'),
      el('span', 'num dim', `${Math.round(m.size_bytes / 1e9)} GB`), st);
    b.title = m.dir;
    b.onmouseenter = () => { hint.textContent = noteOf(m); };
    b.onmouseleave = () => { if (base) hint.textContent = noteOf(base); };
    if (soon) b.disabled = true;
    else b.onclick = () => opts.onPick(m);
    table.append(b);
  }
  box.append(table, hint);
}
function chooseModel(m) {
  if (S.dl && S.dl.state === 'running') { setMsg(tr('A download is running.', '다운로드 중입니다.'), true); return; }
  const d = SET.data || {};
  const st = S.conn && S.conn.state;
  const running = !!d.can_restart && (st === 'ready' || st === 'loading');
  const loaded = running && S.conn.model_label;
  if (!m.downloaded) {
    const partial = m.partial_bytes > 1e8;
    let text = tr(`About ${Math.round(m.size_bytes / 1e9)} GB, saved to ${m.dir}`, `약 ${Math.round(m.size_bytes / 1e9)} GB, 위치 ${m.dir}`);
    if (m.free_bytes != null) text += tr(` · ${gbs(m.free_bytes)} free`, ` · 남은 공간 ${gbs(m.free_bytes)}`);
    if (partial) text += '\n' + tr(`${gbs(m.partial_bytes)} already downloaded: the download continues from there.`, `${gbs(m.partial_bytes)}는 이미 받았습니다. 이어서 받습니다.`);
    if (running) text += '\n' + tr('The current model keeps running while it downloads.', '받는 동안 지금 모델은 그대로 씁니다.');
    confirmBox(tr(`Download the ${m.label} model?`, `${m.label} 모델을 다운로드할까요?`), text, [
      [tr('Cancel', '취소')],
      [partial ? tr('Resume download', '이어서 다운로드') : tr('Download', '다운로드'), () => {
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
function onModelSelected(e) {
  if (SET.saved) SET.saved.model_dir = e.model_dir;
  if (S.settings) S.settings.model_dir = e.model_dir;
  if (SET.data) SET.data.models = e.models;
  $('s-model').value = e.model_dir;
  renderModels($('s-models'), e.models, { onPick: chooseModel });
  settingsChanged();
  requestEstimate();
  const inUse = S.conn && S.conn.model_label === e.label;
  setMsg(inUse ? tr('Saved.', '저장했습니다.') : tr(`Saved: the next server start uses the ${e.label} model.`, `저장했습니다: 다음 서버 시작부터 ${e.label} 모델을 씁니다.`), false);
}
function onPicked(e) {
  if (e.field === 'model_dir') $('s-model').value = e.path;
  settingsChanged();
  requestEstimate();
}

document.querySelectorAll('#settings input, #settings select').forEach((i) => {
  i.addEventListener('change', () => { settingsChanged(); requestEstimate(); });
  i.addEventListener('input', settingsChanged);
});
document.querySelectorAll('#settings [data-pick]').forEach((b) => {
  b.onclick = () => post({ cmd: 'pick_folder', field: b.dataset.pick, prompt: 'Choose the Micrinf model folder' });
});
$('s-cancel').onclick = closeSettings;
$('s-save').onclick = saveSettings;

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
  const m = setupModel() || { label: '', size_bytes: 42e9, partial_bytes: 0 };
  const partial = m.partial_bytes > 1e8;
  const free = m.free_bytes != null ? gbs(m.free_bytes) : '?';
  const need = Math.max(0, m.size_bytes - (m.partial_bytes || 0));
  let text = tr('Choose the model to download. Fewer bits need less memory; more bits stay closer to the original. You can switch later in Settings.',
    '다운로드할 모델을 고르세요. 비트가 적을수록 메모리를 덜 쓰고, 많을수록 원본에 가깝습니다. 나중에 설정에서 바꿀 수 있습니다.');
  text += '\n\n' + tr(`${m.label}: about ${Math.round(m.size_bytes / 1e9)} GB, saved to ${m.dir || '~/.micrinf/models'} · ${free} free`,
    `${m.label}: 약 ${Math.round(m.size_bytes / 1e9)} GB, 위치 ${m.dir || '~/.micrinf/models'} · 남은 공간 ${free}`);
  if (partial) text += '\n' + tr(`${gbs(m.partial_bytes)} already downloaded: the download continues from there.`,
    `${gbs(m.partial_bytes)}는 이미 받았습니다. 이어서 받습니다.`);
  if (m.free_bytes != null && m.free_bytes < need) text += '\n' + tr(`Not enough free space: about ${gbs(need)} more is needed.`, `공간이 부족합니다: 약 ${gbs(need)}가 더 필요합니다.`);
  extra = extra || (S.dl && S.dl.note);
  if (extra) text += '\n\n' + extra;
  panel(tr('Choose a model', '모델 선택'), text, S.dl && S.dl.log,
    [[partial ? tr(`Resume ${m.label} download`, `${m.label} 이어서 다운로드`) : tr(`Download ${m.label}`, `${m.label} 다운로드`), setupDownload, 'primary'],
      BTN_CHOOSE(), BTN_QUIT()]);
  const box = $('panel-models');
  renderModels(box, c.models, { sel: m.repo, onPick: (x) => { S.setupRepo = x.repo; if (S.dl) S.dl.note = null; setupPanel(); } });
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
  if (m && e.done) m.partial_bytes = e.done;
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
    tr('The model is unloaded (about 23 GB freed). Other apps using the API (Zed, Claude Code) lose it too.',
      '모델을 메모리에서 내립니다 (약 23 GB 확보). API를 쓰는 다른 앱(Zed, Claude Code)도 연결이 끊깁니다.'),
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
  const btn = el('button', null, tr('Apply', '적용'));
  const undo = el('button', 'hidden', tr('Undo', '되돌리기'));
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
    const btn = r.querySelector('button');
    btn.disabled = it.state === 'error';
    btn.textContent = it.state === 'applied' ? tr('Apply again', '다시 적용') : tr('Apply', '적용');
    const undo = r.querySelectorAll('button')[1];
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

const EFFORT_VALUES = ['off', 'low', 'high', 'xhigh'];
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
    row.title = `${it.title}\n${it.messages} messages` + (it.parent ? tr(' · continued from a compacted chat', ' · 요약해서 이어간 대화') : '');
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
    row.append(el('span', 'htitle', (it.parent ? '↪ ' : '') + (it.title || '…')), el('span', 'hdate', fmtDate(it.updated)), del);
    row.onclick = () => { closeHistory(); if (it.id !== S.chatId || !S.history.length) post({ cmd: 'load_chat', id: it.id }); };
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
  g.thinkSum.textContent = tr('thinking', '생각');
  t.statsEl.textContent = m.stats || '';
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
  const t = { id: S.nextId++, text: '', think: '', prompt: '', nThink: 0, nText: 0, t0: now(), compact: true };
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
  S.effort = (S.settings && S.settings.effort) || 'off';
  $('effort').value = S.effort;
  S.lastDone = '';
  logEl.innerHTML = '';
  if (S.ready && !quiet) divider('New chat.');
  renderQueue();
  tick();
  input.focus();
}

$('send').onclick = () => { submit(); input.focus(); };
$('stop').onclick = () => { stopTurn(); input.focus(); };
$('newchat').onclick = () => newChat();
$('histbtn').onclick = () => ($('hist').classList.contains('hidden') ? openHistory() : closeHistory());
$('effort').onchange = (e) => {
  S.effort = e.target.value; // this chat only; the default is in Settings
  input.focus();
};
$('q-stop').onclick = () => post({ cmd: 'quit', action: 'stop', remember: $('q-remember').checked });
$('q-keep').onclick = () => post({ cmd: 'quit', action: 'keep', remember: $('q-remember').checked });
$('gear').onclick = openSettings;
$('q-cancel').onclick = () => { $('modal').classList.add('hidden'); input.focus(); };

document.addEventListener('keydown', (e) => {
  if (!$('settings').classList.contains('hidden')) {
    if (e.key === 'Escape' && $('confirm').classList.contains('hidden')) { e.preventDefault(); closeSettings(); }
    else if (e.metaKey && e.key === 's') { e.preventDefault(); saveSettings(); }
    return;
  }
  if (e.metaKey && e.key === ',') { e.preventDefault(); openSettings(); }
  else if (e.metaKey && !e.shiftKey && !e.altKey && e.key === 'n') { e.preventDefault(); newChat(); }
  else if (e.metaKey && e.key === 'y') { e.preventDefault(); $('hist').classList.contains('hidden') ? openHistory() : closeHistory(); }
  else if (e.metaKey && e.key === '.') { e.preventDefault(); stopTurn(); }
  else if (e.ctrlKey && e.key === 'c' && S.busy && !String(window.getSelection())) { e.preventDefault(); stopTurn(); }
  else if (e.key === 'Escape' && !$('modal').classList.contains('hidden')) { $('modal').classList.add('hidden'); }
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

autosize();
tick();
post({ cmd: 'init' });
