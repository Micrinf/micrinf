// The empty chat: how to use the quick panel and "capture and ask", and the two permissions they need, each with its
// state (asked again every 1.5 s while the card is in sight, so that allowing one in System Settings shows at once)
// and its next step. Shown while the chat has no messages, and on request (`permissions`: a capture without the
// permission).
const PERMS = {
  accessibility: {
    name: () => tr('Accessibility', '손쉬운 사용'),
    for: () => tr('reads the text you select, for the quick panel', '선택한 글을 읽습니다 (빠른 실행)'),
  },
  screen: {
    name: () => tr('Screen Recording', '화면 기록'),
    for: () => tr('takes the picture of the area you drag, for capture and ask', '드래그한 영역을 찍습니다 (캡처하고 묻기)'),
  },
};
let permState = null, permTimer = null;
let permAuto = false; // the card was opened by the check at the start (not asked for): it goes once nothing is missing or the chat begins
let welcomeClosed = false; // × closes the card for the rest of this run (a capture without permission opens it again)
function welcomeShortcut(field, fallback) {
  const v = S.settings && S.settings[field];
  return v === '' ? null : shortcutLabel(v || fallback);
}
// the short line under "Ready": the two shortcuts as set now, and dropping images
function renderTips() {
  const q = welcomeShortcut('quick_shortcut', SHORTCUTS.quick.default), c = welcomeShortcut('capture_shortcut', SHORTCUTS.capture.default);
  const tips = [q && tr(`Select text, ${q}`, `글 선택 후 ${q}`), c && tr(`${c}, drag an area to capture`, `${c} 누르고 드래그해 캡처`),
    tr('drop images here', '이미지는 여기로 끌어다 놓기')].filter(Boolean);
  logEl.querySelectorAll('.divider.ready').forEach((d) => { d.textContent = tr('Ready. Ask anything.', '준비되었습니다. 무엇이든 물어보세요.'); });
  logEl.querySelectorAll('.divider.tips').forEach((d) => { d.textContent = tips.join(' · '); });
}
function renderWelcome() {
  const box = $('welcome');
  const q = welcomeShortcut('quick_shortcut', SHORTCUTS.quick.default), c = welcomeShortcut('capture_shortcut', SHORTCUTS.capture.default);
  const key = (k) => (k ? `<kbd>${k}</kbd>` : `<span class="dim">${tr('(shortcut off)', '(단축키 꺼짐)')}</span>`);
  const steps = [
    [tr('Ask about selected text', '선택한 글에 대해 묻기'),
      tr(`Select text in any app and press ${key(q)}. Translate, explain or rewrite it with one click.`,
        `아무 앱에서 글을 선택하고 ${key(q)}를 누르세요. 번역·설명·재작성을 한 번에 합니다.`)],
    [tr('Capture and ask', '캡처하고 묻기'),
      tr(`Press ${key(c)}, then drag over an area of the screen. Ask about the picture, or extract its text.`,
        `${key(c)}를 누르고 화면에서 영역을 드래그하세요. 그 그림에 대해 묻거나 글자를 뽑아냅니다.`)],
    [tr('Chat here', '여기서 대화'),
      tr('Type below, or drop images on the message box.', '아래에 입력하거나, 이미지를 입력창에 끌어다 놓으세요.')],
  ];
  const close = `<button class="w-close icon" aria-label="${tr('Close', '닫기')}">×</button>`;
  const html = [`${close}<div class="w-title">${tr('Getting started', '시작하기')}</div><ol class="w-steps">`];
  for (const [t, d] of steps) html.push(`<li><b>${t}</b><span>${d}</span></li>`);
  html.push(`</ol><div class="w-sub">${tr('Permissions', '권한')}</div><div class="w-perms" id="w-perms"></div>`);
  box.innerHTML = html.join('');
  renderPerms();
}
function renderPerms() {
  const list = $('w-perms');
  if (!list) return;
  list.replaceChildren();
  for (const [which, p] of Object.entries(PERMS)) {
    const on = permState ? !!permState[which] : null;
    // Screen Recording allowed in System Settings counts only for an app started afterwards
    const relaunch = which === 'screen' && !on && permState && permState.screen_asked && permState.bundled;
    const row = el('div', 'w-perm' + (on ? ' ok' : on === false ? ' no' : ''));
    const state = el('span', 'w-state', on === null ? '…' : on ? tr('Allowed', '허용됨') : tr('Not allowed', '허용 안 됨'));
    const text = el('div', 'w-ptext');
    text.append(el('b', null, p.name()), el('span', 'dim', p.for()));
    const btns = el('div', 'w-pbtns');
    if (on === false) {
      const allow = el('button', 'primary', tr('Allow…', '허용…'));
      allow.onclick = () => post({ cmd: 'perm_allow', which });
      const open = el('button', null, tr('Open Settings', '설정 열기'));
      open.onclick = () => post({ cmd: 'perm_settings', which });
      btns.append(allow, open);
      if (relaunch) {
        const again = el('button', null, tr('Reopen Micrinf', 'Micrinf 다시 열기'));
        again.title = tr('macOS applies Screen Recording after the app is opened again', 'macOS는 화면 기록 권한을 앱을 다시 연 뒤에 적용합니다');
        again.onclick = () => post({ cmd: 'perm_relaunch' });
        btns.append(again);
      }
    }
    row.append(state, text, btns);
    list.append(row);
    if (relaunch) list.append(el('div', 'w-note', tr('Turned it on? Reopen Micrinf to apply it.', '켜셨나요? Micrinf를 다시 열어야 적용됩니다.')));
  }
}
// at the start of the app: a permission that a shortcut in use needs is missing → the card opens over the chat
let permAtStart = false;
function checkPermissionsAtStart() {
  if (permAtStart) return;
  permAtStart = 'asking';
  post({ cmd: 'permissions' });
}
function onPermissions(e) {
  // the rows are drawn again only when something changed: a redraw every poll would take the focus and a click away
  const same = permState && JSON.stringify(permState) === JSON.stringify(e);
  permState = e;
  if (permAtStart === 'asking') {
    permAtStart = true;
    if (permMissing(e)) showPermissions(true);
  }
  if (permAuto && !permMissing(e)) { permAuto = false; document.body.classList.remove('perm-open'); updateWelcome(); }
  if (!same) renderPerms();
}
// a permission that a shortcut in use needs is missing
function permMissing(e) {
  const s = S.settings || {};
  return (s.quick_shortcut !== '' && !e.accessibility) || (s.capture_shortcut !== '' && !e.screen);
}
// the card is in sight: the chat is empty (and no setup panel), or it was asked for
function welcomeVisible() {
  return !$('welcome').classList.contains('hidden');
}
function updateWelcome() {
  if (permAuto && (S.history.length || logEl.querySelector('.msg'))) { permAuto = false; document.body.classList.remove('perm-open'); }
  const show = document.body.classList.contains('perm-open') || (!welcomeClosed && !S.history.length && !logEl.querySelector('.msg') && $('panel').classList.contains('hidden'));
  const was = welcomeVisible();
  $('welcome').classList.toggle('hidden', !show);
  if (show && !was) { renderWelcome(); post({ cmd: 'permissions' }); }
  // (not while the window is hidden: nobody sees the state then; it is asked again when the window is shown)
  if (show && !permTimer) permTimer = setInterval(() => { if (welcomeVisible() && document.visibilityState === 'visible') post({ cmd: 'permissions' }); }, 1500);
  if (!show && permTimer) { clearInterval(permTimer); permTimer = null; }
}
function showPermissions(auto) {
  permAuto = auto === true;
  document.body.classList.add('perm-open');
  updateWelcome();
  renderWelcome();
  post({ cmd: 'permissions' });
  $('welcome').scrollIntoView({ block: 'nearest' }); // after the messages of a chat that is not empty
}
$('welcome').addEventListener('click', (e) => {
  if (e.target.closest('.w-close')) { welcomeClosed = true; permAuto = false; document.body.classList.remove('perm-open'); updateWelcome(); }
});
document.addEventListener('visibilitychange', () => { if (welcomeVisible() && document.visibilityState === 'visible') post({ cmd: 'permissions' }); });
// the chat's content changes (a message, a new chat, the setup panel): show or hide the card
new MutationObserver(updateWelcome).observe(logEl, { childList: true });
new MutationObserver(updateWelcome).observe($('panel'), { attributes: true, attributeFilter: ['class'] });
updateWelcome();
