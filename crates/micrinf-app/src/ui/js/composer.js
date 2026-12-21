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
  S.queue.forEach((m) => add(msgText(m)));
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
  // nothing is lost: the text and the images stay where they are
  if (S.encoding) { notice(tr('The images are still being prepared…', '이미지를 준비하는 중입니다…')); return; }
  if (S.draft.length && imageSupport() === false) { if (visionOffer()) offerVision(); else notice(NO_VISION()); return; }
  // (another chat may have been opened with images under the input)
  if (S.draft.length && imagesInUse().length > imgMax()) { notice(TOO_MANY(0)); return; }
  const text = input.value.replace(/\s+$/, '');
  input.value = '';
  recall = null;
  autosize();
  if (text.trim()) { const k = sentLog.indexOf(text); if (k >= 0) sentLog.splice(k, 1); sentLog.push(text); }
  if (!text.trim() && !S.draft.length) {
    if (S.paused) { S.paused = false; pump(); } // Enter on an empty input resumes a paused queue
    return;
  }
  const msg = mkMsg(text, S.draft);
  S.draft = [];
  renderDraft();
  if (S.paused) { S.paused = false; S.queue.unshift(msg); } // sent first, then the queue resumes
  else S.queue.push(msg);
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

const EFFORT_VALUES = ['off', 'low', 'medium', 'high', 'xhigh', 'max'];
const EFFORT_NAMES = { off: 'Off', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'Extra High', max: 'Max' };
const EFFORT_TOKENS = { low: '2K', medium: '8K', high: '16K', xhigh: '32K', max: '∞' };
// the efforts of the model that runs: its server names them when it has not all (Muse Glimmer always thinks)
let ownEfforts = null;
// what the lists show for a stored effort the model does not have (the stored one stays, for the other models)
const shownEffort = (v) => (!ownEfforts || ownEfforts.includes(v) ? v : v === 'max' ? 'xhigh' : 'low');
function showEffort() {
  if (S.conn && S.conn.status && S.conn.status.model_id) ownEfforts = S.conn.status.efforts || null;
  const values = ownEfforts || EFFORT_VALUES, key = values.join() + KO;
  for (const id of ['effort', 's-effort']) {
    const sel = $(id);
    if (sel.dataset.key !== key) { // (only then: a list that is open would close)
      sel.dataset.key = key;
      sel.replaceChildren(...values.map((v) => {
        const tokens = EFFORT_TOKENS[v];
        const off = id === 's-effort' && v === 'off' ? tr('Off (Recommended)', '끔 (추천)') : null;
        const o = el('option', null, off || EFFORT_NAMES[v] + (tokens ? ` (${tokens})` : ''));
        o.value = v;
        return o;
      }));
      sel.value = shownEffort(sel.dataset.stored || 'off');
    }
  }
  $('effort').dataset.stored = S.effort;
  $('effort').value = shownEffort(S.effort);
  $('effort').title = tr('Thinking effort for this chat and the next ones (max thinking tokens in brackets)', '이 대화와 다음 대화의 추론 강도 (괄호 안은 최대 생각 토큰 수)');
}
// the default effort in the settings: the stored one as long as the list still shows it
function settingsEffort(stored) {
  const sel = $('s-effort');
  if (stored === undefined) return sel.value === shownEffort(sel.dataset.stored) ? sel.dataset.stored : sel.value;
  sel.dataset.stored = stored;
  showEffort();
  sel.value = shownEffort(stored);
  return stored;
}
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
  closePanel(); // (History and Documents do not overlap; a document in review stays until a chat is chosen)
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
// the bubble that the steps of a turn with documents and the answer after them belong to
let staticTurn = null;
function renderStatic(m, parentId) {
  if (m.role === 'user' && m.summary) return addSummary(m, parentId);
  if (m.role === 'user') {
    staticTurn = null;
    if (m.doc_pictures || m.hidden) return; // (what the app sent along after a read, not something the user wrote)
    return addUser(m.content, m.images);
  }
  if (m.role === 'tool') { (staticTurn ? staticTurn.body : logEl).append(stepFromMessage(m)); return; }
  if (m.role !== 'assistant') return;
  let t = staticTurn;
  if (t) newSeg(t); else { t = {}; addAssistant(t); }
  staticTurn = m.tool_calls && m.tool_calls.length ? t : null;
  const g = t.seg;
  g.think = m.reasoning_content || '';
  g.text = m.content || '';
  g.tEnd = 1;
  renderSeg(g);
  if (!staticTurn) linkifySources(g.answerEl);
  const th = m.timing && m.timing.thinking_s;
  g.thinkSum.textContent = th != null ? `thinking (${th.toFixed(1)} s)` : tr('thinking', '생각');
  t.statsEl.textContent = m.stats || '';
  if (t.copyBtn && g.text) t.copyBtn.classList.remove('hidden');
  S.lastAsstEl = t.el;
}
// open a saved chat in the window; the next message sends it whole (the server reads it in once)
function restoreChat(c) {
  newChat(true); // (it leaves a document in review too)
  S.chatId = c.id; S.chatCreated = c.created; S.chatTitle = c.title; S.parent = c.parent || null;
  S.effort = EFFORT_VALUES.includes(c.effort) ? c.effort : S.effort;
  showEffort();
  S.ctx = c.ctx || 0;
  S.history = c.messages || [];
  staticTurn = null;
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
  if (last && last.role === 'user' && !last.summary && !S.busy) startTurn(mkMsg(last.content, last.images || []), true);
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
  if (inputFree()) { fillInput(S.pending); S.pending = null; } else S.full = true;
}
// a message goes back into the input box (its text and its images) when that is empty
const inputFree = () => !input.value.trim() && !S.draft.length;
function fillInput(msg) {
  input.value = msgText(msg);
  S.draft = msgImages(msg).slice();
  renderDraft();
  autosize();
}
function putBack(msg) {
  if (inputFree()) fillInput(msg); else S.queue.unshift(msg);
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
  showEffort();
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
  closeDocs();
  if (S.busy) { post({ cmd: 'stop' }); endTurn(S.busy); saveChat(); } // keeps the message that was being answered
  if (S.hold) { clearTimeout(S.hold); S.hold = null; }
  // a message held for Compact goes back into the input box (not when Compact itself starts the new chat)
  if (!quiet && S.pending && inputFree()) fillInput(S.pending);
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
  showEffort();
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
  maybeWarm();
  input.focus();
};
function cancelQuit() {
  $('modal').classList.add('hidden');
  input.focus();
  post({ cmd: 'quit', action: 'cancel' });
}
$('q-stop').onclick = () => post({ cmd: 'quit', action: 'stop', remember: $('q-remember').checked });
$('q-keep').onclick = () => post({ cmd: 'quit', action: 'keep', remember: $('q-remember').checked });
$('gear').onclick = openSettings;
$('q-cancel').onclick = cancelQuit;
$('confirm').addEventListener('mousedown', (e) => { if (e.target === $('confirm')) closeConfirm(true); });
$('modal').addEventListener('mousedown', (e) => {
  if (e.target === $('modal') && !$('q-stop').disabled) cancelQuit();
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
    if (e.key === 'Escape' && !$('q-stop').disabled) { e.preventDefault(); cancelQuit(); }
    return;
  }
  if (!$('settings').classList.contains('hidden')) {
    if (e.key === 'Escape' && $('s-search').value) { e.preventDefault(); $('s-search').value = ''; applySearch(); }
    else if (e.key === 'Escape') { e.preventDefault(); requestCloseSettings(); }
    else if (e.metaKey && e.key === ',') { e.preventDefault(); requestCloseSettings(); }
    else if (e.metaKey && e.key === 'f') { e.preventDefault(); $('s-search').focus(); }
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
// nothing in the page is a link that opens anything: if an address ever got into an <a>, a click does nothing
document.addEventListener('click', (e) => {
  const a = e.target.closest && e.target.closest('a');
  if (a) e.preventDefault();
});
document.addEventListener('auxclick', (e) => { if (e.target.closest && e.target.closest('a')) e.preventDefault(); });

