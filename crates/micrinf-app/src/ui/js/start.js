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
  loc($('histbtn-text'), 'textContent', '기록');
  loc($('histbtn'), 'title', '저장된 대화 (⌘Y)');
  loc($('hist-title'), 'textContent', '기록');
  loc($('newchat-text'), 'textContent', '새 대화');
  loc($('newchat'), 'title', '새 대화 (⌘N)');
  loc($('gear'), 'title', '설정 (⌘,)');
  loc($('gear'), 'aria-label', '설정');
  loc(input, 'placeholder', 'Micrinf에 메시지 보내기');
  loc(input, 'title', 'Enter 전송 · Shift+Enter 줄바꿈 · ↑ 이전 메시지');
  loc($('keys'), 'innerHTML', '<span><kbd>⏎</kbd> 보내기</span><span><kbd>⇧⏎</kbd> 줄바꿈</span><span><kbd>↑</kbd> 이전 메시지</span>');
  loc($('effort-label'), 'textContent', '추론');
  loc($('effort'), 'title', '이 대화와 다음 대화의 추론 강도 (괄호 안은 최대 생각 토큰 수)');
  loc($('lightbox'), 'aria-label', '이미지');
  renderAttach();
  docsLabels();
  loc($('send'), 'textContent', '전송');
  loc($('send'), 'title', '전송 (Enter)');
  loc($('stop'), 'textContent', '중지');
  loc($('stop'), 'title', '답변 중지 (⌘.)');
  loc($('settings'), 'aria-label', '설정');
  loc($('s-title'), 'textContent', '설정');
  loc($('s-uilang-label'), 'textContent', '언어');
  loc($('s-theme-label'), 'textContent', '화면 모드');
  loc($('s-theme-auto'), 'textContent', '자동');
  loc($('s-theme-light'), 'textContent', '라이트');
  loc($('s-theme-dark'), 'textContent', '다크');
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
  loc($('s-legend'), 'innerHTML', '바꾸는 즉시 저장됩니다. <span class="rtag">재시작</span> 서버를 다시 시작할 때 적용');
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
  loc($('s-ca-label'), 'textContent', '캡처 버튼');
  loc($('s-quick-text'), 'textContent', '단축키로 열기');
  loc($('s-quick-default'), 'textContent', '기본값');
  loc($('s-cap-label'), 'textContent', '캡처해서 묻기');
  loc($('s-cap-text'), 'textContent', '단축키로 열기');
  loc($('s-cap-default'), 'textContent', '기본값');
  loc($('s-updates-label'), 'textContent', '업데이트');
  loc($('s-updates-text'), 'textContent', '하루에 한 번 새 버전 확인');
  loc($('s-sec-replies'), 'textContent', '답변');
  loc($('s-effort-label'), 'textContent', '기본 추론 강도');
  loc(opt('s-effort', 'off'), 'textContent', '끔 (추천)');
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
  loc($('s-cancel'), 'textContent', '완료');
  loc($('s-restart'), 'textContent', '서버 다시 시작');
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
  if (welcomeVisible()) renderWelcome();
  renderTips();
  if (SET.data && !$('settings').classList.contains('hidden')) rerenderSettings();
  renderSrv();
  renderDocs();
  if (OCR.open && OCR.id != null) renderReview();
  ctxLine();
  renderQueue();
  tick();
}
function rerenderSettings(discard) {
  const scroll = $('s-inner').scrollTop;
  const vals = discard ? [] : [...document.querySelectorAll('#settings input, #settings select')].map((x) => [x, x.value, x.checked]);
  const actions = readActions(), shortcuts = readShortcuts(); // before the form is filled again
  const search = $('s-search').value;
  if (SET.plan) SET.data.plan = SET.plan;
  SET.data.settings = SET.saved; // (the saved copy may be newer than the data the page was opened with)
  $('s-ctx-opts').textContent = ''; // rebuilt with the new language (a choice there applies at once: nothing to keep)
  showSettings(SET.data);
  for (const [x, v, c] of vals) {
    if (!x.isConnected) continue;
    if (x.type === 'checkbox' || x.type === 'radio') x.checked = c; else x.value = v;
  }
  if (!discard) { fillShortcuts(shortcuts); fillActions(actions); }
  $('s-search').value = search;
  applySearch();
  settingsChanged();
  $('s-inner').scrollTop = scroll;
}
document.querySelectorAll('#s-uilang button').forEach((b) => {
  b.onclick = () => setUiLang(b.dataset.lang, true);
});
// Settings › Appearance (top): '' = this Mac's, 'light' or 'dark'. The app sets it for all its windows at once
// (`set_theme`, no Save needed); the pages follow through prefers-color-scheme.
function setTheme(theme, save) {
  document.querySelectorAll('#s-theme button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.theme === theme)));
  if (!save) return;
  post({ cmd: 'set_theme', theme });
  if (SET.saved) SET.saved.theme = theme;
  if (S.settings) S.settings.theme = theme;
}
document.querySelectorAll('#s-theme button').forEach((b) => {
  b.onclick = () => setTheme(b.dataset.theme, true);
});

applyLocale();
autosize();
tick();
post({ cmd: 'init' });
