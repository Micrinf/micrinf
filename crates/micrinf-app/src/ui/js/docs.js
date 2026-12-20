// ---------------------------------------------------------------- Documents (OCR): the panel with the list
// The documents converted by `micrinf ocr` (the app reads `~/.micrinf/ocr`, see src/ocr/mod.rs). The list is the CLI's
// own index.json: a running conversion is a "running" entry; the panel asks for the list every 2 s while it is open. It
// slides in from the left beside the chat (as History opens from the right); a document opens in the main area
// (review.js) and the panel stays for choosing another. Esc goes back one step: the review, then the panel.

const OCR = {
  open: false,       // the Documents panel is open (the chat stays beside it)
  list: [],          // index entries, newest first
  error: null,       // the index cannot be read
  run: null,         // files of the last call that failed with no entry of their own: {state: failed, file, error}
  queue: { waiting: [], running: [] }, // names of the files in the app's queue and of those the running call reads
  enabled: true,     // the OCR switch of Settings (off: nothing new is converted; Markdown files are still added)
  pendingPage: 0,    // the page to show when the document being opened arrives (a source clicked in the chat)
  models: null,      // why the OCR models cannot be used (null: they can): {kind: not_folder | missing, ...}
  note: null,        // a passing message (a drop that was refused)
  listJson: '',      // what the list was drawn from (not drawn again when the poll brings the same)
  timer: null,
  id: null,          // the document in review (it replaces the chat in the main area), null: the chat
  doc: null,         // its regions, {pages: [...]}
  md: '',            // its whole Markdown
  page: 0,
  sel: null,         // the selected region's id
  chat: null,        // the chat's scroll {top, bottom} while a document is in review
  imgs: new Map(),   // "<doc id>/<path>" -> data URL of a picture of a document
};
const OCR_POLL_MS = 2000;

const DOCS_W = 340; // the panel's width (CSS pixels); on a narrow window it covers the chat instead of pushing it

function docsLabels() {
  $('docsbtn-text').textContent = tr('Documents', '문서');
  $('docsbtn').title = tr('Documents (⌘D)', '문서 (⌘D)');
  $('docs-panel').setAttribute('aria-label', tr('Documents', '문서'));
  $('docs-title').textContent = tr('Documents', '문서');
  $('docs-where').textContent = '~/.micrinf/ocr';
  $('docs-close').title = tr('Close (Esc)', '닫기 (Esc)');
  $('docs-read').textContent = tr('Add document…', '문서 추가…');
  $('docs-read').title = tr('Add PDFs, pictures of pages or Markdown files (⇧⌘O)', 'PDF, 페이지 사진, Markdown 파일을 추가 (⇧⌘O)');
  $('docs-about').textContent = tr('Convert to Markdown: PDFs and PNG or JPEG pictures become Markdown with the text, tables, formulas and pictures. Markdown files are kept as they are. It runs on this Mac, nothing leaves it. Documents are kept in ~/.micrinf/ocr.',
    'Markdown으로 변환: PDF와 PNG·JPEG 그림을 글, 표, 수식, 그림이 담긴 Markdown으로 바꿉니다. Markdown 파일은 그대로 보관합니다. 이 Mac에서만 실행되며 밖으로 나가지 않습니다. 문서는 ~/.micrinf/ocr에 저장됩니다.');
  $('rv-back').textContent = tr('‹ Chat', '‹ 채팅');
  $('rv-back').title = tr('Back to the chat (Esc)', '채팅으로 돌아가기 (Esc)');
  $('docs-review').setAttribute('aria-label', tr('Document', '문서'));
  $('rv-prev').setAttribute('aria-label', tr('Previous page', '이전 페이지'));
  $('rv-next').setAttribute('aria-label', tr('Next page', '다음 페이지'));
  $('rv-copy').textContent = tr('Copy Markdown', 'Markdown 복사');
  $('rv-reveal').textContent = tr('Show in Finder', 'Finder에서 보기');
  $('rv-delete').textContent = tr('Delete…', '삭제…');
}

// what the app needs to know of the layout, to tell a drop on the panel or the review (convert) from one on the chat
function docsView() {
  post({ cmd: 'ocr_view', panel: OCR.open ? Math.min(DOCS_W, Math.round(innerWidth * 0.88)) : 0, review: OCR.id != null });
}
function openDocs() {
  if (OCR.open) return;
  closeHistory(); // (History and Documents do not overlap)
  OCR.open = true;
  $('docs-panel').classList.add('open');
  $('docs-panel').setAttribute('aria-hidden', 'false');
  document.body.classList.add('docs-panel');
  docsView();
  post({ cmd: 'ocr_models' });
  clearInterval(OCR.timer);
  OCR.timer = setInterval(() => { if (!document.hidden) post({ cmd: 'ocr_list' }); }, OCR_POLL_MS);
  renderDocs();
}
// only the panel; a document in review stays
function closePanel() {
  if (!OCR.open) return;
  OCR.open = false;
  clearInterval(OCR.timer);
  OCR.timer = null;
  $('docs-panel').classList.remove('open');
  $('docs-panel').setAttribute('aria-hidden', 'true');
  document.body.classList.remove('docs-panel', 'dragging', 'drag-docs');
  docsView();
  if (OCR.id == null) input.focus();
}
// the review and the panel: back to the chat (New Chat, a chat chosen in History, ⌘D with the panel open)
function closeDocs() {
  closeReview();
  closePanel();
}
function toggleDocs() { if (OCR.open) closeDocs(); else openDocs(); }
function readDocument() {
  openDocs();
  post({ cmd: 'ocr_pick' });
}

// "3/10 pages" while a document of several pages is being converted, else the number of its pages
function docPages(d) {
  const p = d.status === 'running' ? d.progress : null;
  if (p && p.total > 1) return tr(`${p.done}/${p.total} pages`, `${p.done}/${p.total}쪽`);
  if (d.kind === 'markdown') return 'Markdown';
  return d.pages > 0 ? tr(`${d.pages} page${d.pages === 1 ? '' : 's'}`, `${d.pages}쪽`) : '';
}

// the reasons the CLI gives for a file it cannot convert, in the app's language; an unknown one stays as it is
function docError(text) {
  const t = String(text || '');
  const known = [
    [/not a PDF file/, 'not a PDF file', 'PDF 파일이 아닙니다'],
    [/cannot be read \(damaged/, 'the PDF is damaged and cannot be opened', 'PDF가 손상되어 열 수 없습니다'],
    [/protected by a password/, 'the PDF is protected by a password: remove the protection first', '비밀번호로 보호된 PDF입니다. 먼저 보호를 해제하세요'],
    [/PDF: the file has no pages/, 'the PDF has no pages', 'PDF에 페이지가 없습니다'],
    [/only PNG and JPEG are supported/, 'only PNG, JPEG and PDF files can be converted', 'PNG, JPEG, PDF 파일만 변환할 수 있습니다'],
    [/image: invalid (PNG|JPEG)/, 'the picture cannot be opened (damaged?)', '그림을 열 수 없습니다 (손상되었나요?)'],
    [/the conversion stopped before it was finished/, 'the conversion stopped before it was finished', '변환이 끝나기 전에 중단되었습니다'],
    [/is not UTF-8 text/, 'the file is not UTF-8 text', 'UTF-8 텍스트 파일이 아닙니다'],
    [/is too large \((\d+) MB; at most (\d+) MB\)/, 'the Markdown file is too large (at most 8 MB)', 'Markdown 파일이 너무 큽니다 (최대 8 MB)'],
    [/is above the limit of/, 'the picture is too large', '그림이 너무 큽니다'],
  ];
  for (const [re, en, ko] of known) if (re.test(t)) return tr(en, ko);
  const page = t.match(/PDF: page (\d+) cannot be read/);
  if (page) return tr(`page ${page[1]} of the PDF cannot be read`, `PDF의 ${page[1]}쪽을 읽을 수 없습니다`);
  return t;
}
// the status pill of a row
function docStatus(d) {
  if (d.status === 'waiting') return ['wait', tr('Waiting', '대기')];
  if (d.status === 'running') return ['busy', tr('Converting…', '변환 중…')];
  if (d.status === 'done') return ['ok', tr('Done', '완료')];
  return ['err', tr('Failed', '실패')];
}
function renderDocs() {
  docsLabels();
  if (!OCR.open) return;
  renderBanner();
  renderDocsSwitchBar();
  const rows = $('docs-rows');
  rows.textContent = '';
  const empty = $('docs-empty');
  // files the call converts that have no running entry yet (the CLI writes it when it has opened the file), then the waiting
  const queued = OCR.queue.running.length + OCR.queue.waiting.length > 0;
  empty.classList.toggle('hidden', OCR.list.length > 0 || queued || !!OCR.error);
  if (!empty.classList.contains('hidden')) {
    empty.textContent = '';
    empty.append(el('div', 'docs-empty-title', tr('No documents yet', '아직 문서가 없습니다')),
      el('div', null, tr('Drop a PDF, a picture of a page or a Markdown file here, or choose File › Add Document… (⇧⌘O).',
        'PDF, 페이지 사진, Markdown 파일을 여기에 끌어다 놓거나 파일 › 문서 추가… (⇧⌘O)을 고르세요.')));
  }
  for (const name of OCR.queue.running) {
    if (!OCR.list.some((d) => d.status === 'running' && d.name === name)) rows.append(docRow({ name, status: 'running', pages: 0, created: '' }));
  }
  for (const name of OCR.queue.waiting) rows.append(docRow({ name, status: 'waiting', pages: 0, created: '' }));
  for (const d of OCR.list) rows.append(docRow(d));
}
function docRow(d) {
  const row = el('div', 'hist-item doc-row' + (d.status === 'done' ? ' openable' : '') + (d.replaced_by ? ' replaced' : '') + (d.id && d.id === OCR.id ? ' current' : ''));
  const [cls, label] = docStatus(d);
  const when = Date.parse(d.created);
  const meta = [when ? fmtDate(when) : '', docPages(d),
    d.replaced_by ? tr('replaced by a newer conversion', '더 새로 변환한 문서로 대체됨') : ''].filter(Boolean).join(' · ');
  // (a finished document that is not replaced has the switch for chats; the others have none)
  row.append(d.chat_on === true || d.chat_on === false ? docSwitch(d) : el('span', 'sw sm ph'));
  row.append(el('span', 'htitle dname', d.name || d.id), el('span', 'pill ' + cls, label));
  if (d.id && d.status !== 'running') {
    const del = el('button', 'ddel', '✕');
    del.title = tr('Delete this document', '이 문서 삭제');
    del.onclick = (ev) => { ev.stopPropagation(); askDelete(d); };
    row.append(del);
  } else row.append(el('span', 'ddel ph')); // (the delete button's space stays, so the pills line up)
  if (meta) row.append(el('span', 'hdate dmeta', meta));
  if (d.status === 'failed' && d.error) row.append(el('div', 'derr', docError(d.error)));
  // (a document converted again without success: the earlier result is back)
  if (d.status === 'done' && d.error) row.append(el('div', 'derr', tr('The last conversion failed; this is the earlier result: ', '마지막 변환에 실패해 이전 결과를 보여 줍니다: ') + docError(d.error)));
  if (d.id) {
    row.title = d.path || d.name;
    if (d.status === 'done') {
      row.tabIndex = 0;
      row.setAttribute('role', 'button');
      row.onclick = () => openDoc(d.id);
      row.onkeydown = (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openDoc(d.id); } };
    }
  }
  return row;
}
// the OCR model is missing: say so, with the way to get it (the row of Settings › Models › OCR models)
function renderModelsMissing() {
  const box = $('docs-models');
  const r = OCRM.rows[0];
  // switched off in Settings: say so, with a button that turns it on (the list stays usable; Markdown files are still added)
  if (OCR.enabled === false) {
    box.classList.remove('hidden');
    const n = OCR.queue.waiting.length;
    $('docs-models-text').textContent = tr('OCR is off: PDFs and pictures are not converted' + (n ? `, and ${n} file${n > 1 ? 's' : ''} wait${n > 1 ? '' : 's'} until it is on` : '') + '. Markdown files can still be added.',
      'OCR이 꺼져 있습니다: PDF와 그림은 변환하지 않습니다' + (n ? `. 기다리는 파일 ${n}개는 켤 때까지 기다립니다` : '') + '. Markdown 파일은 계속 추가할 수 있습니다.');
    $('docs-models-dl').textContent = tr('Turn on', '켜기');
    $('docs-models-dl').classList.remove('hidden');
    $('docs-models-set').textContent = tr('OCR models in Settings', '설정의 OCR 모델');
    return;
  }
  box.classList.toggle('hidden', !OCR.models);
  if (!OCR.models) return;
  const dl = r && OCRM.running[r.id];
  const partial = OCR.models.kind === 'missing';
  let text = partial ? tr('The OCR model is incomplete.', 'OCR 모델을 다 받지 않았습니다.')
    : tr('Converting needs the OCR model, which is not downloaded yet' + (r ? ` (about ${ocrmGb(r.bytes)})` : '') + '.',
      '변환하려면 OCR 모델이 필요한데 아직 받지 않았습니다' + (r ? ` (약 ${ocrmGb(r.bytes)})` : '') + '.');
  if (dl) text = tr(`Downloading the OCR model: ${ocrmGb(dl.done)} of ${ocrmGb(dl.total)}`, `OCR 모델을 받는 중: ${ocrmGb(dl.done)} / ${ocrmGb(dl.total)}`);
  else if (r && OCRM.failed[r.id]) text += '\n' + OCRM.failed[r.id];
  $('docs-models-text').textContent = text;
  $('docs-models-dl').textContent = partial ? tr('Resume download…', '이어서 다운로드…') : tr('Download…', '다운로드…');
  $('docs-models-dl').classList.toggle('hidden', !r || !!dl);
  $('docs-models-set').textContent = tr('OCR models in Settings', '설정의 OCR 모델');
}
// above the list: the index cannot be read, the conversion of this app (running with no entry yet, or failed), a passing note
function renderBanner() {
  const b = $('docs-banner');
  let text = null, bad = false;
  renderModelsMissing();
  if (OCR.error) { text = OCR.error; bad = true; }
  else if (OCR.note) { text = OCR.note; bad = true; }
  else if (OCR.run && OCR.run.state === 'failed') {
    text = tr(`Could not convert ${OCR.run.file}: `, `${OCR.run.file}을(를) 변환하지 못했습니다: `) + docError(OCR.run.error);
    bad = true;
  }
  b.classList.toggle('hidden', text == null);
  b.classList.toggle('bad', bad);
  b.textContent = text || '';
}
function flashDocs(text) {
  OCR.note = text;
  renderBanner();
  clearTimeout(flashDocs.t);
  flashDocs.t = setTimeout(() => { OCR.note = null; if (OCR.open) renderBanner(); }, 6000);
}
function askDelete(d) {
  confirmBox(tr('Delete this document?', '이 문서를 삭제할까요?'),
    tr(`${d.name} and its pages are removed from this Mac. The original file is not touched.`,
      `${d.name}과(와) 그 페이지가 이 Mac에서 지워집니다. 원본 파일은 그대로 둡니다.`),
    [[tr('Cancel', '취소')], [tr('Delete', '삭제'), () => post({ cmd: 'ocr_delete', id: d.id }), 'danger']]);
}

// the reasons Rust gives for a file that is not queued, and for a delete that is refused
function refusedText(why) {
  const t = {
    'not a PDF, PNG, JPEG or Markdown file': ['not a PDF, PNG, JPEG or Markdown file', 'PDF, PNG, JPEG, Markdown 파일이 아닙니다'],
    'the Markdown file could not be stored': ['the Markdown file could not be stored', 'Markdown 파일을 저장하지 못했습니다'],
    'already waiting or being converted': ['already waiting or being converted', '이미 대기 중이거나 변환 중입니다'],
    'the document is still being converted': ['the document is still being converted', '이 문서는 아직 변환 중입니다'],
    'the micrinf command-line tool was not found (it comes with the app)': ['the micrinf command-line tool was not found (it comes with the app)', 'micrinf 명령줄 도구를 찾지 못했습니다 (앱에 들어 있습니다)'],
  }[why];
  return t ? tr(t[0], t[1]) : docError(why);
}

function onOcrEvent(e) {
  switch (e.ev) {
    case 'ocr_list': {
      const json = JSON.stringify([e.docs, e.error, e.run, e.queue, e.models, e.enabled]);
      OCR.run = e.run || null;
      OCR.queue = e.queue || { waiting: [], running: [] };
      OCR.models = e.models || null;
      OCR.enabled = e.enabled !== false;
      OCR.list = e.docs || [];
      OCR.error = e.error || null;
      if (OCR.id != null && !OCR.list.some((d) => d.id === OCR.id)) closeReview(); // deleted elsewhere
      if (!$('settings').classList.contains('hidden')) renderOcrModels(); // "in use" while a conversion runs
      renderDocsInd();
      if (json !== OCR.listJson) { OCR.listJson = json; renderDocs(); }
      return;
    }
    case 'ocr_models': return renderOcrModels(e.rows), (OCR.open && renderBanner());
    case 'ocr_run':
      if (e.state === 'refused') return flashDocs((e.file ? e.file + ': ' : '') + refusedText(e.error));
      return;
    case 'ocr_dropped': return document.body.classList.remove('dragging', 'drag-docs');
    case 'ocr_deleted': return e.error ? flashDocs(tr('Could not delete: ', '삭제하지 못했습니다: ') + refusedText(e.error)) : undefined;
    case 'ocr_model': return onOcrModel(e);
    case 'ocr_doc': return onDocLoaded(e);
    case 'ocr_image': return onImageLoaded(e);
  }
}

$('docsbtn').onclick = toggleDocs;
$('docs-close').onclick = closePanel;
$('docs-read').onclick = () => post({ cmd: 'ocr_pick' });
$('docs-models-dl').onclick = () => {
  const r = OCRM.rows[0];
  if (!r) return;
  if (OCR.enabled === false && r.state === 'complete') post({ cmd: 'ocr_enable', on: true }); else ocrmAskDownload(r);
};
$('docs-models-set').onclick = () => { S.settingsSection = 'ocr'; openSettings(); };
// (a file dropped on the panel or a document in review is taken by the app itself, which converts it: window/ocr.rs)
// the drop target is shown where the file would go: the panel and the review convert, the chat's input attaches
function dragOver(e) {
  const files = e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');
  if (!files) return;
  document.body.classList.toggle('drag-docs', OCR.id != null || !!(e.target.closest && e.target.closest('#docs-panel')));
}
document.addEventListener('dragover', dragOver);
document.addEventListener('dragenter', dragOver);
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('drag-docs'); });
document.addEventListener('drop', () => document.body.classList.remove('drag-docs'));
// Esc goes back one step (the review, then the panel); the arrow keys turn the page of a document in review
document.addEventListener('keydown', (e) => {
  if ((!OCR.open && OCR.id == null) || e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
  if (!$('confirm').classList.contains('hidden') || !$('modal').classList.contains('hidden') || !$('settings').classList.contains('hidden')) return;
  if (e.key === 'Escape') {
    e.preventDefault();
    if (OCR.id != null) closeReview(); else closePanel();
  } else if (OCR.id != null && (e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) {
    e.preventDefault();
    gotoPage(OCR.page + (e.key === 'ArrowRight' ? 1 : -1));
  }
});
window.addEventListener('resize', () => { if (OCR.open) docsView(); });
