// The buttons of the quick panel and of the capture panel: one editor, used for both lists (`ACTION_LISTS`). The built-in
// ones show their own name and request, ready to be edited; what is left as it was is saved empty, so that it follows
// the app's language and later versions.
const ACTIONS_MAX = 4;
const ACTION_LISTS = {
  quick: {
    field: 'quick_actions', catalog: 'quick_buttons', box: 's-qa',
    what: () => tr('What to do with the selected text', '선택한 글로 무엇을 할지'),
    examples: () => [
      [tr('Summary', '요약'), tr('Sum the text up in three lines. Output only the summary.', '글을 세 줄로 요약하세요. 요약만 출력하세요.')],
      [tr('Polite', '존댓말로'), tr('Rewrite the text politely, as for a colleague or customer. Output only the result.', '글을 동료나 고객에게 보내는 정중한 존댓말로 바꾸세요. 결과만 출력하세요.')],
      [tr('Reply', '답장 쓰기'), tr('Write a short, friendly reply to this message in its language.', '이 메시지에 보낼 짧고 친절한 답장을 같은 언어로 쓰세요.')],
      [tr('To Japanese', '일본어로'), tr('Translate the text into natural Japanese. Output only the translation.', '글을 자연스러운 일본어로 번역하세요. 번역문만 출력하세요.')],
    ],
    hint: () => [tr('These are the defaults: edit a name or request directly. ↺ brings a default back, × removes a button.', '지금 보이는 것이 기본값입니다. 이름과 요청 문구를 바로 고치세요. ↺ 기본값으로, × 지우기.'),
      tr('Example: in Explain, change "2-4 short sentences" to "one sentence a child understands". <code>{target}</code> becomes Korean, or English when the text is Korean. The buttons under Add are examples: click one, then edit it. Up to 4 buttons.',
        '수정 예: 추가설명의 "짧은 문장 2~4개나 목록으로"를 "초등학생도 알 수 있는 한 문장으로"로 바꾸기. <code>{target}</code>은 글이 한국어면 영어, 아니면 한국어로 바뀝니다. "추가" 옆 버튼은 예시이니 눌러서 넣은 뒤 고치면 됩니다. 최대 4개.')],
  },
  capture: {
    field: 'capture_actions', catalog: 'capture_buttons', box: 's-ca',
    what: () => tr('What to do with the picture', '그림으로 무엇을 할지'),
    examples: () => [
      [tr('Summary', '요약'), tr('Sum up what the picture shows in three lines. Output only the summary.', '그림의 내용을 세 줄로 요약하세요. 요약만 출력하세요.')],
      [tr('Code', '코드'), tr('Write out the code in the picture as text in a code block. Output only the code.', '그림 안의 코드를 코드 블록의 글로 옮기세요. 코드만 출력하세요.')],
      [tr('Table', '표로'), tr('Write the data in the picture as a Markdown table. Output only the table.', '그림 안의 자료를 마크다운 표로 옮기세요. 표만 출력하세요.')],
      [tr('To Japanese', '일본어로'), tr('Translate the text in the picture into natural Japanese. Output only the translation.', '그림 안의 글을 자연스러운 일본어로 번역하세요. 번역문만 출력하세요.')],
    ],
    hint: () => [tr('These are the defaults: edit a name or request directly. ↺ brings a default back, × removes a button.', '지금 보이는 것이 기본값입니다. 이름과 요청 문구를 바로 고치세요. ↺ 기본값으로, × 지우기.'),
      tr('The request is sent with the picture. The buttons under Add are examples: click one, then edit it. Up to 4 buttons.',
        '요청 문구는 그림과 함께 보내집니다. "추가" 옆 버튼은 예시이니 눌러서 넣은 뒤 고치면 됩니다. 최대 4개.')],
  },
};
function builtIn(l, id, lang) {
  return (((SET.data || {})[l.catalog] || {})[lang || (KO ? 'ko' : 'en')] || []).find((b) => b.id === id);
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
  const add = (name, prompt, text) => {
    const b = el('button', null, text);
    b.type = 'button';
    b.title = prompt || tr('An empty button of your own', '직접 쓰는 빈 버튼');
    b.onclick = () => {
      const row = actionRow(l, { id: '', name, prompt });
      $(l.box + '-list').append(row);
      actionsChanged(l);
      row.querySelector(name ? 'textarea' : 'input').focus();
    };
    return b;
  };
  $(l.box + '-examples').replaceChildren(...l.examples().map(([n, p]) => add(n, p, n)), add('', '', tr('Empty', '빈 버튼')));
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
  $(l.box + '-reset').addEventListener('click', () => fillActionList(l, (((SET.data || {})[l.catalog]) || { ko: [] }).ko.map((b) => ({ id: b.id, name: '', prompt: '' }))));
}
