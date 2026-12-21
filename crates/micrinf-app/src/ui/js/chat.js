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
function addUser(text, images) {
  const m = el('div', 'msg user');
  m.append(el('div', 'who', 'you'));
  if (images && images.length) m.append(imageStrip(images));
  if (text || !(images && images.length)) m.append(el('div', 'body', text));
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
  korean: ['vocabulary tuned for Korean, English and code', '한국어·영어·코드에 맞춘 어휘'],
  global: ['all languages', '모든 언어'],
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
  S.queue.slice(0, 5).forEach((msg, i) => {
    const text = msgText(msg) + (msgImages(msg).length ? ` [${tr(`${msgImages(msg).length} image${msgImages(msg).length > 1 ? 's' : ''}`, `이미지 ${msgImages(msg).length}장`)}]` : '');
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

function startTurn(msg, resend) {
  const text = msgText(msg), images = msgImages(msg);
  const t = { id: S.nextId++, text: '', think: '', prompt: msg, nThink: 0, nText: 0, t0: now(),
    stamps: [] };
  // resend: the last user message is already in the history (generated again after a larger context)
  if (!resend) {
    S.history.push(images.length ? { role: 'user', content: text, images } : { role: 'user', content: text });
    t.userEl = addUser(text, images);
  }
  t.resend = !!resend;
  S.full = false;
  ctxLine();
  addAssistant(t);
  S.busy = t;
  setBusy(true);
  scroller.scrollTop = scroller.scrollHeight;
  // ctx: the server's token count after the last turn (the app compacts first when this message would pass 90 %)
  post({ cmd: 'send', id: t.id, effort: S.effort, messages: S.history, ctx: S.ctx, vision: imageSupport() === true, max_images: imgMax() });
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
      S.settings = e.settings;
      if (e.settings) { setUiLang(e.settings.ui_lang || '', false); setTheme(e.settings.theme || '', false); }
      if (welcomeVisible()) renderWelcome();
      checkPermissionsAtStart();
      S.effort = e.effort || 'off';
      S.lastEffort = S.effort;
      showEffort();
      if (e.levels) S.levels = e.levels;
      return;
    case 'settings_data': return showSettings(e);
    case 'settings_saved': return onSaved(e);
    case 'estimate': renderEstimate(e.estimate); return renderCtxOptions(e.plan);
    case 'ctx_changing':
      return ctxStatus(e.waiting ? tr('Changes after the current answer…', '지금 답변이 끝나면 바꿉니다…') : tr('Changing context…', '문맥 바꾸는 중…'));
    case 'ctx_changed': return onCtxChanged(e);
    case 'lock_experts': return onLockExperts(e);
    case 'picked': return onPicked(e);
    case 'model_selected': return onModelSelected(e);
    case 'lang_mode_saved': return onLangModeSaved(e);
    case 'conn': return onConn(e);
    // File and Chat in the menu bar: the same as the page's own shortcuts
    case 'permissions': return onPermissions(e);
    case 'menu':
      // not behind a dialog (a question, the quit question, the stopping note)
      if (e.what !== 'permissions' && (!$('confirm').classList.contains('hidden') || !$('modal').classList.contains('hidden'))) return;
      if (e.what !== 'stop' && !$('settings').classList.contains('hidden')) {
        requestCloseSettings();
        if (!$('settings').classList.contains('hidden')) return; // it stays open: a field is invalid, or the save is on its way
      }
      if (e.what === 'documents') toggleDocs();
      else if (e.what === 'read_document') readDocument();
      else if (e.what === 'new_chat') newChat();
      else if (e.what === 'history') { if ($('hist').classList.contains('hidden')) openHistory(); else closeHistory(); }
      else if (e.what === 'attach') $('attach').click();
      else if (e.what === 'stop') stopTurn();
      else if (e.what === 'permissions') showPermissions();
      return;
    case 'open_settings':
      S.settingsSection = e.section || null;
      if ($('settings').classList.contains('hidden')) openSettings();
      else if (e.section === 'quick') $('s-quick-label').scrollIntoView({ block: 'center' });
      else if (e.section) $('s-connect-h').scrollIntoView({ block: 'start' });
      return;
    case 'download': return onDownload(e);
    case 'offer_vision': return offerVision();
    case 'update':
      if (e.show) S.updateHidden = null;
      return renderUpdate(e.update);
    case 'connect': return renderConnect(e.snippets);
    case 'hotkey_failed':
      return e.which === 'capture' ? notice(tr(
        `⚠ The capture shortcut ${e.shortcut} could not be registered. Another app may be using it: choose other keys in Settings.`,
        `⚠ 캡처 단축키 ${e.shortcut} 등록에 실패했습니다. 다른 앱이 쓰고 있을 수 있으니 설정에서 다른 키를 고르세요.`)) : notice(tr(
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
  if (e.ev.startsWith('ocr_')) return onOcrEvent(e);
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
    // a turn that looked into documents: the notice to keep with the user message, a step, a further model call
    case 'docs_note': { const um = lastUserMessage(); if (um) um.docs_note = e.note; return; }
    case 'doc_step': addStep(t, e); return;
    case 'round': renderSeg(g); newSeg(t); return;
    case 'done': {
      t.tEnd = now();
      if (!g.tEnd) g.tEnd = now();
      if (e.usage && e.usage.prompt_tokens != null) S.ctx = e.usage.prompt_tokens + (e.usage.completion_tokens || 0);
      for (const m of e.messages || []) S.history.push(m);
      S.lastAsstEl = t.el;
      renderTurn(t);
      linkifySources(t.seg.answerEl);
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
          putBack(t.prompt);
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
  if (log && log.length) {
    // follow the newest line unless the reader scrolled up
    const atEnd = lg.classList.contains('hidden') || lg.scrollHeight - lg.scrollTop - lg.clientHeight < 8;
    lg.textContent = log.join('\n');
    lg.classList.remove('hidden');
    if (atEnd) lg.scrollTop = lg.scrollHeight;
  }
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
  renderAttach();
  showEffort();
  if (!$('settings').classList.contains('hidden')) { renderStats(); renderSpecNow(); renderLocked(); }
  const wasReady = S.ready;
  S.ready = c.state === 'ready';
  if (S.ready && !wasReady && typeof maybeWarm === 'function') maybeWarm();
  if (c.status && c.status.model_id) {
    // model · bits · language mode (korean / global, for a model with both output heads)
    const mode = serverMode(c.status);
    $('model').textContent = (c.model_label ? modelName({ family: c.model_family, label: c.model_label }) : c.status.model_id) +
      (mode ? ' · ' + mode : '') + (c.status.engine === 'fake' ? ' · fake engine' : '');
  }
  switch (c.state) {
    case 'ready':
      if (!dlPanel()) $('panel').classList.add('hidden');
      if (!wasReady) {
        if (!logEl.children.length) {
          divider('', 'ready');
          divider('', 'tips');
          renderTips();
        }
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
      if (c.other) { otherModelPanel(c.other); break; }
      if (c.low_memory) { lowMemoryPanel(c); break; }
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

// another process has a model in memory: one at a time
function otherModelPanel(o) {
  const who = o.url ? tr(`The server at ${o.url}`, `${o.url} 서버`) : o.pid ? tr(`A chat in a terminal (process ${o.pid})`, `터미널의 채팅(프로세스 ${o.pid})`) : tr('Another Micrinf process', '다른 Micrinf 프로세스');
  panel(tr('Another model is already in memory', '다른 모델이 이미 올라가 있습니다'),
    tr(`${who} is using it. A second model does not fit and could make the Mac stop responding.`, `${who}에서 쓰고 있습니다. 하나를 더 올리면 메모리가 부족해 Mac이 멈출 수 있습니다.`)
      + '\n' + (o.can_stop ? tr('Stopping it ends the answers it is writing.', '그쪽을 끄면 작성 중이던 답변은 중단됩니다.') : tr('End it there, then try again.', '그쪽을 종료한 뒤 다시 시도해 주세요.')), null,
    o.can_stop ? [[tr('Stop it and start', '그쪽을 끄고 시작'), () => post({ cmd: 'stop_other' }), 'primary'], [tr('Retry', '다시 시도'), () => post({ cmd: 'retry' })]] : [BTN_RETRY()]);
}

// other programs lock so much memory that the model cannot fit
function lowMemoryPanel(c) {
  const m = c.low_memory;
  panel(tr('Not enough memory for the model', '모델을 올릴 메모리가 부족합니다'),
    tr(`Other programs hold ${gb(m.wired)} of ${gb(m.physical)}, and the model needs about ${gb(m.need)}. The Mac could stop responding.`, `다른 프로그램이 ${gb(m.physical)} 중 ${gb(m.wired)}를 쓰고 있고, 모델에는 약 ${gb(m.need)}가 필요합니다. 그대로 시작하면 Mac이 멈출 수 있습니다.`)
      + usersLine(c.memory_users), null, [BTN_RETRY(), [tr('Start anyway', '그래도 시작'), () => post({ cmd: 'start_anyway' })]]);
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


// the user's own last message (not what the app added after a read)
function lastUserMessage() {
  for (let i = S.history.length - 1; i >= 0; i--) {
    const m = S.history[i];
    if (m.role === 'user' && !m.doc_pictures && !m.hidden) return m;
  }
  return null;
}
