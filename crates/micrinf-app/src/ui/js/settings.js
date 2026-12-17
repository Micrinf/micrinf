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
  setHint('s-tier-hint', tr('For contexts that do not fit in memory, up to 1M. Experimental, off by default.', '메모리에 안 맞는 문맥용(1M까지). 실험적, 기본은 꺼짐.'),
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
    if (!bad.length) post({ cmd: 'estimate', settings: s });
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
// The slider: 32K to the largest context that fits (with the SSD cache: to 1M). Dragging shows the memory, letting go
// applies it. `reset`: back to the current size (the page opens, or after a change)
function renderCtxOptions(plan, reset) {
  if (plan) SET.plan = plan;
  plan = SET.plan;
  if (!plan) return;
  const box = $('s-ctx-opts'), points = plan.points;
  $('s-ctx-more').classList.toggle('hidden', !points.length);
  if (!points.length) {
    box.replaceChildren(el('div', 'cnote bad', tr('Not even a 32K context fits with this model: choose a smaller model above.',
      '이 모델은 32K 문맥도 이 Mac의 메모리에 들어가지 않습니다. 위에서 더 작은 모델을 고르세요.')));
    return;
  }
  let range = box.querySelector('input');
  if (!range) {
    range = document.createElement('input');
    range.type = 'range'; range.min = 0; range.step = 1; range.id = 's-ctx-range';
    range.oninput = () => showCtxPoint(SET.plan.points[range.value].context);
    range.onchange = () => setContext(SET.plan.points[range.value].context);
    const bar = el('div', 'membar');
    bar.append(el('i', 'model'), el('i', 'ctx'), el('i', 'free'), el('i', 'lock'));
    const head = el('div', 'ctxhead'), rec = el('button', 'link');
    rec.onclick = () => setContext(SET.plan.recommended);
    head.append(el('b'), el('span', 'cnote'), rec);
    const ends = el('div', 'ctxends');
    ends.append(el('span'), el('span'));
    box.replaceChildren(head, range, ends, bar, el('div', 'cnote mem'), el('div', 'cnote ssd'));
    reset = true;
  }
  const at = reset ? (SET.saved ? SET.saved.max_context : DEFAULT_CTX) : points[Math.min(range.value, points.length - 1)].context;
  range.max = points.length - 1;
  // (a size between two steps, or below 32K: the nearest step, the label says the real one)
  range.value = points.reduce((best, p, i) => Math.abs(p.context - at) < Math.abs(points[best].context - at) ? i : best, 0);
  range.setAttribute('aria-label', tr('Context size', '문맥 크기'));
  const ends = box.querySelectorAll('.ctxends span'), last = points[points.length - 1].context;
  ends[0].textContent = ctxLabel(points[0].context);
  ends[1].textContent = ctxLabel(last) + ' · ' + (last > (plan.mac_max || 0) ? tr('with the SSD', 'SSD 사용') : tr('most for this Mac', '이 Mac 최대'));
  box.querySelector('.ssd').textContent = plan.ssd
    ? tr(`Above ${ctxLabel(plan.mac_max || 0)} a part is kept on the SSD: much slower.`, `${ctxLabel(plan.mac_max || 0)}보다 크면 일부를 SSD에 두어 많이 느립니다.`)
    : tr('Up to 1M with "Beyond memory (SSD)" under Advanced, but much slower.', '고급의 "메모리 초과 (SSD)"를 켜면 1M까지 쓸 수 있지만 많이 느립니다.');
  $('s-ctx-more-sum').textContent = tr('Advanced settings', '고급 설정');
  showCtxPoint(at);
}
// the label, the bar and the notes for the context `n`; `share`: the experts' share while its slider is dragged
function showCtxPoint(n, share) {
  const box = $('s-ctx-opts'), plan = SET.plan;
  const p = plan.points.reduce((a, b) => Math.abs(b.context - n) < Math.abs(a.context - n) ? b : a);
  const total = p.total_bytes, locked = p.lock_bytes;
  const rec = plan.recommended, limit = plan.limit_bytes || total, lock = plan.lockable_bytes;
  box.querySelector('.ctxhead b').textContent = ctxLabel(n);
  box.querySelector('.ctxhead .cnote').textContent = n === rec ? tr('recommended', '추천') : '';
  const b = box.querySelector('.ctxhead button');
  b.classList.toggle('hidden', !rec || n === rec);
  b.textContent = rec ? tr(`Use ${ctxLabel(rec)} (recommended)`, `추천 ${ctxLabel(rec)} 쓰기`) : '';
  const width = (sel, bytes) => { box.querySelector(sel).style.width = Math.min(100, 100 * bytes / limit) + '%'; };
  // (hatched: the experts that are not locked and may leave memory between answers)
  const set = SET.saved ? SET.saved.lock_experts : null, at = share ?? set ?? plan.expert_share;
  const free = plan.expert_bytes * (100 - at) / 100;
  width('.membar .model', plan.model_bytes - free);
  width('.membar .ctx', total - plan.model_bytes);
  width('.membar .free', free);
  box.querySelector('.membar .free').classList.toggle('hidden', !free);
  const over = lock ? locked - lock : 0;
  box.querySelector('.membar').classList.toggle('tight', over > 0);
  const mark = box.querySelector('.membar .lock');
  mark.classList.toggle('hidden', !lock || lock >= limit || !$('s-ctx-more').open);
  if (lock) mark.style.left = 100 * lock / limit + '%';
  box.querySelector('.mem').textContent = tr(`Memory ${gb(total)} of ${gb(limit)}`, `메모리 ${gb(total)} / ${gb(limit)}`) + ' · '
    + (over > 0 ? tr('tight: may slow down beside other large apps', '빠듯함: 큰 앱을 함께 쓰면 느려질 수 있습니다') : tr('comfortable', '여유 있음'))
    + (free ? tr(` · ${gb(free)} may leave when idle`, ` · 쉴 때 ${gb(free)}는 비울 수 있음`) : '');
  // the advanced part: how much of the experts stays locked, and what the system lets the server lock
  const range = $('s-lock');
  if (share == null) range.value = at;
  $('s-lock-label').textContent = tr('MoE experts kept in memory', '메모리에 상주시킬 MoE 전문가');
  range.setAttribute('aria-label', $('s-lock-label').textContent);
  $('s-lock-size').textContent = `${at}% (${gb(plan.expert_bytes * at / 100)} / ${gb(plan.expert_bytes)})` + (set == null && share == null ? tr(' · default', ' · 기본값') : '');
  $('s-lock-auto').textContent = tr('Default', '기본값으로');
  $('s-lock-auto').classList.toggle('hidden', set == null);
  $('s-lock-hint').textContent = at >= 100 ? tr('All of them stay in memory between answers: the next answer starts fastest.', '쉬는 동안에도 전부 메모리에 남아 다음 답이 가장 빨리 시작됩니다.')
    : tr(`The other ${100 - at}% may leave memory between answers when other apps need it; the next answer then starts later. While answering, all of them are in memory.`,
      `나머지 ${100 - at}%는 쉬는 동안 다른 앱이 필요하면 자리를 내주며, 그러면 다음 답이 늦게 시작됩니다. 답하는 동안에는 전부 메모리에 올라갑니다.`);
  renderLocked();
  const wired = locked - free, out = lock ? wired - lock : 0;
  $('s-wired').textContent = !lock ? '' : tr(`Locked in memory (wired): ${gb(wired)}, this Mac allows about ${gb(lock)} (the red line).`,
    `메모리 고정(wired): ${gb(wired)} / 이 Mac 한도 약 ${gb(lock)} (막대의 빨간 선).`)
    + (out > 0 ? ' ' + tr(`${gb(out)} do not fit and stay unlocked.`, `한도를 넘는 ${gb(out)}는 고정되지 않습니다.`) : '');
}
// what the running server has locked now, and the wired memory of the whole Mac (as Activity Monitor shows it)
function renderLocked() {
  const st = S.conn && S.conn.state === 'ready' && S.conn.status;
  $('s-locked').textContent = !st || !st.memory_locked_bytes || !st.system_wired_bytes ? ''
    : tr(`Now: ${gb(st.memory_locked_bytes)} locked by Micrinf, ${gb(st.system_wired_bytes)} wired on the whole Mac. While answering and for some seconds after, macOS holds the whole model.`,
      `지금: Micrinf 고정 ${gb(st.memory_locked_bytes)} · Mac 전체 wired ${gb(st.system_wired_bytes)}. 답하는 동안과 끝난 뒤 잠시는 macOS가 모델 전체를 잡아 둡니다.`);
}
function shownCtx() { return SET.plan.points[$('s-ctx-range').value].context; }
$('s-lock').oninput = () => showCtxPoint(shownCtx(), Number($('s-lock').value));
$('s-lock').onchange = (ev) => { ev.stopPropagation(); setLockExperts(Number($('s-lock').value)); };
$('s-lock-auto').onclick = () => setLockExperts(null);
function setLockExperts(share) {
  if (SET.saved) SET.saved.lock_experts = share;
  if (S.settings) S.settings.lock_experts = share;
  post({ cmd: 'set_lock_experts', share });
  showCtxPoint(shownCtx());
}
function onLockExperts(e) {
  ctxStatus(e.live ? tr('Changed', '변경됨') : tr('Saved: used from the next server start', '저장됨: 다음 서버 시작부터 쓰입니다'));
}
$('s-ctx-more').addEventListener('toggle', () => { if (SET.plan && SET.plan.points.length) showCtxPoint(shownCtx()); });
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

