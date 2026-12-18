// The buttons of the quick panel and of the capture panel: one editor, used for both lists (`ACTION_LISTS`). The built-in
// ones show their own name and request, ready to be edited; what is left as it was is saved empty, so that it follows
// the app's language and later versions.
const ACTIONS_MAX = 4;
const ACTION_LISTS = {
  quick: {
    field: 'quick_actions', catalog: 'quick_buttons', box: 's-qa',
    what: () => tr('What to do with the selected text', '선택한 글로 무엇을 할지'),
    hint: () => [tr('These are the defaults: edit a name or request directly. ↺ brings a default back, × removes a button.', '지금 보이는 것이 기본값입니다. 이름과 요청 문구를 바로 고치세요. ↺ 기본값으로, × 지우기.'),
      tr('Example: in Explain, change "2-4 short sentences" to "one sentence a child understands". <code>{target}</code> becomes Korean, or English when the text is Korean. The buttons under Add are examples: click one, then edit it. Up to 4 buttons.',
        '수정 예: 추가설명의 "짧은 문장 2~4개나 목록으로"를 "초등학생도 알 수 있는 한 문장으로"로 바꾸기. <code>{target}</code>은 글이 한국어면 영어, 아니면 한국어로 바뀝니다. "추가" 옆 버튼은 예시이니 눌러서 넣은 뒤 고치면 됩니다. 최대 4개.')],
  },
  capture: {
    field: 'capture_actions', catalog: 'capture_buttons', box: 's-ca',
    what: () => tr('What to do with the picture', '그림으로 무엇을 할지'),
    hint: () => [tr('These are the defaults: edit a name or request directly. ↺ brings a default back, × removes a button.', '지금 보이는 것이 기본값입니다. 이름과 요청 문구를 바로 고치세요. ↺ 기본값으로, × 지우기.'),
      tr('The request is sent with the picture. The buttons under Add are examples: click one, then edit it. Up to 4 buttons.',
        '요청 문구는 그림과 함께 보내집니다. "추가" 옆 버튼은 예시이니 눌러서 넣은 뒤 고치면 됩니다. 최대 4개.')],
  },
};
// the built-in buttons and the examples (`example`) of a list, in the app's language or `lang`
const catalogOf = (l, lang) => ((SET.data || {})[l.catalog] || {})[lang || (KO ? 'ko' : 'en')] || [];
function builtIn(l, id, lang) {
  return id ? catalogOf(l, lang).find((b) => b.id === id) : undefined;
}
function actionRow(l, a) {
  const d = builtIn(l, a.id) || { name: '', prompt: '' };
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
  prompt.placeholder = d.prompt || l.what();
  const back = el('button', null, '↺'), del = el('button', null, '×');
  back.type = del.type = 'button';
  back.title = tr('Back to the default', '기본값으로');
  del.title = tr('Remove', '지우기');
  const changed = () => { back.disabled = !a.id || (name.value === d.name && prompt.value === d.prompt); settingsChanged(); };
  name.addEventListener('input', changed);
  prompt.addEventListener('input', changed);
  back.onclick = () => { name.value = d.name; prompt.value = d.prompt; changed(); };
  del.onclick = () => { item.remove(); actionsChanged(l); };
  back.disabled = !a.id || (name.value === d.name && prompt.value === d.prompt);
  item.append(name, prompt, back, del);
  return item;
}
function actionsChanged(l) {
  const list = $(l.box + '-list'), n = list.children.length;
  list.querySelectorAll('.qa-item button:last-child').forEach((b) => { b.disabled = n < 2; });
  $(l.box + '-examples').querySelectorAll('button').forEach((b) => { b.disabled = n >= ACTIONS_MAX; });
  $(l.box + '-add-text').textContent = n >= ACTIONS_MAX ? tr('Remove one (×) to add:', '하나를 지우면(×) 추가:') : tr('Add:', '추가:');
  settingsChanged();
}
function fillActionList(l, list) {
  $(l.box + '-list').replaceChildren(...(list || []).slice(0, ACTIONS_MAX).map((a) => actionRow(l, a)));
  // an example keeps its id: left as it is, it follows the app's language like a built-in button
  const add = (id, prompt, text) => {
    const b = el('button', null, text);
    b.type = 'button';
    b.title = prompt || tr('An empty button of your own', '직접 쓰는 빈 버튼');
    b.onclick = () => {
      const row = actionRow(l, { id, name: '', prompt: '' });
      $(l.box + '-list').append(row);
      actionsChanged(l);
      row.querySelector(id ? 'textarea' : 'input').focus();
    };
    return b;
  };
  $(l.box + '-examples').replaceChildren(...catalogOf(l).filter((b) => b.example).map((b) => add(b.id, b.prompt, b.name)), add('', '', tr('Empty', '빈 버튼')));
  $(l.box + '-reset').textContent = tr('All defaults', '모두 기본값');
  const [short, long] = l.hint();
  setHint(l.box + '-hint', short, long);
  actionsChanged(l);
}
function readActionList(l) {
  return [...$(l.box + '-list').children].map((item) => {
    const id = item.dataset.id, d = ['ko', 'en'].map((x) => builtIn(l, id, x)).filter(Boolean);
    const own = (v, k) => (d.some((b) => b[k] === v.trim()) ? '' : v.trim());
    return { id, name: own(item.querySelector('input').value, 'name'), prompt: own(item.querySelector('textarea').value, 'prompt') };
  });
}
// both lists, as the settings keep them (`quick_actions`, `capture_actions`)
const fillActions = (s) => Object.values(ACTION_LISTS).forEach((l) => fillActionList(l, s[l.field]));
const readActions = () => Object.fromEntries(Object.values(ACTION_LISTS).map((l) => [l.field, readActionList(l)]));
for (const l of Object.values(ACTION_LISTS)) {
  $(l.box + '-reset').addEventListener('click', () => fillActionList(l, catalogOf(l, 'ko').filter((b) => !b.example).map((b) => ({ id: b.id, name: '', prompt: '' }))));
}
