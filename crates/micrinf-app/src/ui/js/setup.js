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
      const mx = SET.plan && SET.plan.mac_max >= sn.min_context ? Math.max(SET.plan.recommended, sn.min_context) : 0;
      const b = mx
        ? el('button', 'link', tr(`Use ${ctxLabel(mx)} (recommended)`, `${ctxLabel(mx)}로 늘리기 (추천)`))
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

