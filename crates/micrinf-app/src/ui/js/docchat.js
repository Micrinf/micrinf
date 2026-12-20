// ---------------------------------------------------------------- documents in the chat
// A finished document has a switch in the Documents list (ON: a chat may search and read it, OFF: it does not know of
// it), the same for all chats. Here: the quiet "Documents: N on" line by the composer, the steps of a turn that looked
// into documents ("Searched for …", "Read report.pdf, pages 3-4", which open to show what was found), and the sources: a
// document and page named in an answer (or listed in a step) open the review at that page. A source carries only a
// document id (12 hex digits) and a page number, both checked; it is not a link. No link in the app opens anything (see
// common.js `fmtText`), so nothing in a document or an answer can send the user anywhere.

const DC = { on: 0 };
const DOC_ID = /^[0-9a-f]{12}$/;

// The server reads the start of a chat with documents (rules, tools, list) before the first message, when it is idle: the app
// checks that nothing runs and nothing is in the server's memory, and a message of the user cancels it.
let warmKey = '', warmTimer = null;
function maybeWarm() {
  clearTimeout(warmTimer);
  warmTimer = setTimeout(() => {
    if (!S.ready || DC.on === 0 || S.busy || S.history.length) return;
    const key = OCR.list.filter((d) => d.chat_on === true).map((d) => d.id).sort().join(',') + '|' + S.effort + '|' + (S.conn && S.conn.status ? S.conn.status.pid : '');
    if (key === warmKey) return;
    warmKey = key;
    post({ cmd: 'docs_warm', effort: S.effort });
  }, 1500);
}

// "Documents: 3 on" above the input, with the models to use for documents (the 1.9-bit model tends to give an earlier
// answer again when asked for more); a click opens the Documents list
function renderDocsInd() {
  DC.on = OCR.list.filter((d) => d.chat_on === true).length;
  const b = $('docs-ind');
  b.classList.toggle('hidden', DC.on === 0);
  b.textContent = tr(`Documents: ${DC.on} on`, `문서 ${DC.on}개 켜짐`);
  $('docs-rec').classList.toggle('hidden', DC.on === 0);
  $('docs-rec').textContent = tr(' · 2.5-bit or higher recommended for documents', ' · 문서 채팅은 2.5비트 이상 모델 권장');
  maybeWarm();
  b.title = tr('The chat may search and read these documents. Click to change.', '대화에서 이 문서들을 검색하고 읽을 수 있습니다. 눌러서 바꿉니다.');
}
$('docs-ind').onclick = () => { openDocs(); };

// the switch of one document in the list
function docSwitch(d) {
  const on = d.chat_on === true;
  const sw = el('button', 'sw sm' + (on ? ' on' : ''));
  sw.type = 'button';
  sw.setAttribute('role', 'switch');
  sw.setAttribute('aria-checked', String(on));
  sw.setAttribute('aria-label', tr(`Let chats look into ${d.name}`, `대화에서 ${d.name} 사용`));
  sw.title = on ? tr('On: chats may search and read it. Click to turn off.', '켜짐: 대화에서 검색하고 읽을 수 있습니다. 누르면 꺼집니다.')
    : tr('Off: chats do not know of it. Click to turn on.', '꺼짐: 대화에서 이 문서를 알지 못합니다. 누르면 켭니다.');
  sw.append(el('span', 'knob'));
  sw.onclick = (ev) => {
    ev.stopPropagation();
    d.chat_on = !on;
    OCR.listJson = '';
    renderDocs(); renderDocsInd();
    post({ cmd: 'ocr_chat_switch', id: d.id, on: !on });
  };
  return sw;
}
// "all on / all off" at the head of the list
function renderDocsSwitchBar() {
  const n = OCR.list.filter((d) => d.chat_on === true || d.chat_on === false).length;
  $('docs-sw').classList.toggle('hidden', n === 0);
  $('docs-sw-label').textContent = tr('Chats may look into', '대화에서 사용');
  $('docs-all-on').textContent = tr('All on', '모두 켜기');
  $('docs-all-off').textContent = tr('All off', '모두 끄기');
}
$('docs-all-on').onclick = () => post({ cmd: 'ocr_chat_all', on: true });
$('docs-all-off').onclick = () => post({ cmd: 'ocr_chat_all', on: false });

// ---- the steps of a turn
const stepName = (s) => s.name || tr('a document', '문서');
function stepLabel(s) {
  if (s.error) return tr('Could not look into the documents', '문서를 찾아볼 수 없었습니다');
  if (s.tool === 'search') {
    return tr(`Searched for “${s.query}” · ${s.found} found`, `“${s.query}” 검색 · ${s.found}건`);
  }
  const n = stepName(s), p = s.pages || '';
  const plural = /[-,]/.test(p);
  let text;
  if (s.section) text = tr(`Read ${n}, section “${s.section}”`, `${n}의 “${s.section}” 부분 읽음`);
  else if (p) text = tr(`Read ${n}, page${plural ? 's' : ''} ${p}`, `${n} ${p}쪽 읽음`);
  else text = tr(`Read ${n}`, `${n} 읽음`);
  if (s.parts > 1) text += tr(` (part ${s.part} of ${s.parts})`, ` (${s.part}/${s.parts})`);
  return text;
}
// a source: a document and a page, as plain text that opens the review (never an address)
function sourceChip(id, page, text) {
  const c = el('span', 'src', text);
  if (!DOC_ID.test(id || '')) return c;
  c.setAttribute('role', 'button');
  c.tabIndex = 0;
  c.title = tr('Open in the review', '검토 화면에서 열기');
  const go = () => openSource(id, page);
  c.onclick = (ev) => { ev.stopPropagation(); go(); };
  c.onkeydown = (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); go(); } };
  return c;
}
function openSource(id, page) {
  if (!DOC_ID.test(id)) return;
  const n = Number.isInteger(page) && page > 0 && page < 100000 ? page : 0;
  if (!OCR.list.length) post({ cmd: 'ocr_list' });
  OCR.pendingPage = n;
  openDoc(id);
}
function stepBlock(step, text) {
  const d = el('details', 'step' + (step.error ? ' bad' : ''));
  d.append(el('summary', null, stepLabel(step)));
  const body = el('div', 'step-body');
  if (step.error) body.append(el('div', 'dim', String(step.error)));
  else if (step.tool === 'search') {
    for (const h of step.hits || []) {
      const row = el('div', 'hit');
      const where = [h.name || '', h.page ? tr(`page ${h.page}`, `${h.page}쪽`) : '', h.heading || ''].filter(Boolean).join(' · ');
      row.append(sourceChip(h.doc, h.page || 0, where), el('div', 'snip', h.snippet || ''));
      body.append(row);
    }
    if (!(step.hits || []).length) body.append(el('div', 'dim', tr('Nothing found.', '찾은 것이 없습니다.')));
  } else {
    const first = parseInt(String(step.pages || '').split(/[-,]/)[0], 10);
    body.append(sourceChip(step.document, Number.isInteger(first) ? first : 0, tr('Open in the review', '검토 화면에서 열기')));
    const t = String(text || '');
    body.append(el('pre', 'snip', t.length > 2000 ? t.slice(0, 2000) + '…' : t));
  }
  d.append(body);
  return d;
}
// live: a step of the running turn goes under what the model said so far
function addStep(t, e) {
  renderSeg(t.seg);
  t.body.append(stepBlock(e.step, e.text));
}
// saved: the step of a tool message
function stepFromMessage(m) { return stepBlock(m.step || { tool: 'read', error: tr('(the step was not kept)', '(단계가 저장되지 않았습니다)') }, m.content); }

// ---- sources in an answer: "report.pdf, page 3" (a document the chat has looked into) becomes a chip
function docNamesInChat() {
  const names = new Map();
  for (const m of S.history) {
    const s = m.step;
    if (!s) continue;
    if (s.document && s.name) names.set(s.document, s.name);
    for (const h of s.hits || []) if (h.doc && h.name) names.set(h.doc, h.name);
  }
  return names;
}
const PAGE_AFTER = /^[^\n.]{0,24}?(?:\bpages?\s*|\bpp?\.\s*)(\d{1,5})|^[^\n.]{0,24}?(\d{1,5})\s*(?:쪽|페이지)/i;
function linkifySources(root) {
  const names = docNamesInChat();
  if (!names.size) return;
  const list = [...names].sort((a, b) => b[1].length - a[1].length);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) if (!walker.currentNode.parentElement.closest('.src, pre, code')) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const text = node.nodeValue;
    for (const [id, name] of list) {
      const i = text.indexOf(name);
      if (i < 0) continue;
      const m = PAGE_AFTER.exec(text.slice(i + name.length));
      const end = i + name.length + (m ? m[0].length : 0);
      const page = m ? parseInt(m[1] || m[2], 10) : 0;
      const frag = document.createDocumentFragment();
      frag.append(text.slice(0, i), sourceChip(id, page, text.slice(i, end)), text.slice(end));
      node.replaceWith(frag);
      break; // (one source per text node and pass; the rest of the text is handled when it is rendered again)
    }
  }
}

setTimeout(() => post({ cmd: 'ocr_list' }), 400); // (the "Documents: N on" line needs the list before the panel is opened)
