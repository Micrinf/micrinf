// ---------------------------------------------------------------- Settings > Models > OCR models
// A second table under the VLM / LLM models, of the same look: one row per OCR model (the app sends the rows, so more
// models are more rows). The first column is a switch: ON = documents can be converted, OFF = the app does not use the
// model (its files stay on disk; a running conversion finishes, nothing new starts, waiting files wait). Turning it ON
// without the files asks, then downloads (a stopped download resumes). Removing the files is a quiet action of its own,
// shown only while the switch is off; a click on the row itself does nothing. State: downloading x of y, incomplete,
// on, off, in use. `micrinf ocr` loads the model only while it converts and frees it when it ends.
const OCRM = { rows: [], running: {}, failed: {} };
const ocrmGb = (b) => (b / 1e9).toFixed(1) + ' GB';
const ocrmMem = (r) => tr(`~${Math.round(r.memory / 1e9)} GB`, `약 ${Math.round(r.memory / 1e9)} GB`);
// a conversion is running (the queue of the Documents panel or a running entry): the reading model is in use
const ocrConverting = () => OCR.queue.running.length > 0 || OCR.list.some((d) => d.status === 'running');
const ocrOn = (r) => r.enabled !== false && r.state === 'complete';
function ocrmState(r) {
  const dl = OCRM.running[r.id];
  if (dl) return [tr(`downloading ${ocrmGb(dl.done)} of ${ocrmGb(dl.total)}`, `${ocrmGb(dl.done)} / ${ocrmGb(dl.total)} 받는 중`), false];
  if (r.state === 'complete') {
    if (ocrConverting()) return [tr('in use', '사용 중'), true];
    return r.enabled === false ? [tr('off', '꺼짐'), false] : [tr('on', '켜짐'), true];
  }
  if (r.state === 'partial') return [tr('incomplete', '이어받기'), false];
  return [tr('not downloaded', '받지 않음'), false];
}
function ocrmSwitch(r) {
  const sw = el('button', 'sw' + (ocrOn(r) || OCRM.running[r.id] ? ' on' : ''));
  sw.type = 'button';
  sw.setAttribute('role', 'switch');
  sw.setAttribute('aria-checked', String(ocrOn(r)));
  sw.setAttribute('aria-label', tr(`Use ${r.name} to convert documents`, `${r.name}으로 문서 변환`));
  sw.title = ocrOn(r) ? tr('On: documents can be converted. Click to turn off.', '켜짐: 문서를 변환할 수 있습니다. 누르면 꺼집니다.')
    : tr('Off: the app does not use this model. Click to turn on.', '꺼짐: 앱이 이 모델을 사용하지 않습니다. 누르면 켭니다.');
  sw.disabled = !!OCRM.running[r.id];
  sw.append(el('span', 'knob'));
  sw.onclick = () => ocrmToggle(r);
  return sw;
}
function renderOcrModels(rows) {
  if (rows) OCRM.rows = rows;
  const box = $('s-ocrm');
  if (!box || !OCRM.rows.length) return;
  $('s-ocrm-label').textContent = tr('OCR models', 'OCR 모델');
  box.textContent = '';
  const table = el('div', 'model-table ocr-table');
  const head = el('div', 'model-row model-headrow');
  head.append(el('span'), el('span', null, tr('Model', '모델')), el('span', 'num', tr('Memory', '메모리')), el('span', 'num', tr('On disk', '용량')), el('span', 'num', tr('State', '상태')));
  table.append(head);
  const hint = el('div', 'model-hint');
  let waiting = false;
  for (const r of OCRM.rows) {
    const [text, ok] = ocrmState(r);
    const b = el('div', 'model-row model' + (r.enabled === false ? ' off' : ''));
    b.style.cursor = 'default';
    const name = el('span', 'model-name stack');
    const main = el('span', 'mn-main');
    main.append(el('b', null, r.name));
    if (r.link) main.append(el('span', 'tag tag-dir', tr('link', '링크')));
    // only what the state allows: stop a download, resume a stopped one
    const act = OCRM.running[r.id] ? [tr('Cancel', '취소'), () => ocrmAskRemove(r)] : r.state === 'partial' ? [tr('Resume…', '이어받기…'), () => ocrmAskDownload(r)] : null;
    if (act) {
      const btn = el('button', 'vision-add', act[0]);
      btn.type = 'button';
      btn.onclick = act[1];
      main.append(btn);
    }
    name.append(main);
    if (r.secondary) name.append(el('span', 'mn-fam', r.secondary));
    // removing the files: a quiet action of its own, only while the switch is off
    if (r.enabled === false && r.state !== 'none' && !OCRM.running[r.id] && !ocrConverting()) {
      const rm = el('button', 'quiet', r.link ? tr('Remove the link…', '링크 지우기…') : tr('Remove the files…', '파일 지우기…'));
      rm.type = 'button';
      rm.onclick = () => ocrmAskRemove(r);
      name.append(rm);
    }
    const size = r.disk != null ? r.disk : r.bytes;
    b.append(ocrmSwitch(r), name, el('span', 'num dim', ocrmMem(r)), el('span', 'num dim', ocrmGb(size)), el('span', 'num state' + (ok ? ' ok' : ''), text));
    b.title = r.dir;
    table.append(b);
    if (r.enabled === false && (ocrConverting() || OCR.queue.waiting.length)) waiting = true;
  }
  const err = Object.values(OCRM.failed)[0];
  hint.textContent = err || (waiting
    ? tr('Turned off: the conversion that is running finishes; the files waiting stay waiting until it is turned on.', '꺼짐: 변환 중인 문서는 끝까지 변환하고, 기다리는 파일은 켤 때까지 기다립니다.')
    : tr('The OCR model takes about 3 GB of memory, only while it converts a document. Off, the app leaves it alone; its files stay on disk.',
      'OCR 모델은 문서를 변환하는 동안에만 약 3 GB의 메모리를 사용합니다. 끄면 앱이 사용하지 않으며 파일은 디스크에 그대로 둡니다.'));
  hint.classList.toggle('bad', !!err);
  box.append(table, hint);
}
function ocrmFailure(e) {
  if (e.code === 'login') return tr('Sign in to Hugging Face (hf auth login in Terminal, or set HF_TOKEN), then try again.', 'Hugging Face에 로그인하세요 (터미널에서 hf auth login 또는 HF_TOKEN 설정). 그 다음 다시 시도하세요.');
  if (e.code === 'unavailable') return tr('The OCR model is not available yet (not published, or private to another account).', 'OCR 모델을 아직 받을 수 없습니다 (아직 공개되지 않았거나 다른 계정의 비공개 모델입니다).');
  if (e.code === 'busy') return tr('A document is being converted with these files. Remove them when it is done.', '이 파일로 문서를 변환하고 있습니다. 끝난 뒤에 지우세요.');
  if (e.code === 'link') return tr('This folder is a link: it is not changed by a download.', '이 폴더는 링크라서 다운로드로 바꾸지 않습니다.');
  return tr('The download failed: ', '다운로드에 실패했습니다: ') + (e.msg || '');
}
function ocrmDownload(r) {
  delete OCRM.failed[r.id];
  post({ cmd: 'ocr_enable', on: true }); // (asking for the model is turning it on)
  OCRM.running[r.id] = { done: 0, total: r.bytes || 0 };
  renderOcrModels();
  post({ cmd: 'ocr_model_download', id: r.id });
}
// the confirm before a download (also from the Documents panel)
function ocrmAskDownload(r) {
  const part = r.state === 'partial';
  let text = tr(`About ${ocrmGb(r.bytes)}, saved to ${r.dir}`, `약 ${ocrmGb(r.bytes)}, 위치 ${r.dir}`);
  if (r.free_bytes != null) text += tr(` · ${gbs(r.free_bytes)} free`, ` · 남은 공간 ${gbs(r.free_bytes)}`);
  text += '\n' + tr('It is loaded into memory only while it converts a document.', '문서를 변환하는 동안에만 메모리에 올라갑니다.');
  confirmBox(tr(`Download ${r.name}?`, `${r.name}을(를) 다운로드할까요?`), text, [[tr('Cancel', '취소')],
    [part ? tr('Resume download', '이어서 다운로드') : tr('Download', '다운로드'), () => ocrmDownload(r), 'primary']]);
}
function ocrmAskRemove(r) {
  if (ocrConverting() && !OCRM.running[r.id]) { setMsg(tr('The OCR model is in use: it can be removed when the conversion is done.', 'OCR 모델을 사용 중입니다. 변환이 끝나면 지울 수 있습니다.'), true); return; }
  const dl = !!OCRM.running[r.id];
  const text = r.link
    ? tr(`${r.dir} is a link: only the link is removed, the files it points to stay. Documents cannot be converted until the model is downloaded again.`,
      `${r.dir}은(는) 링크입니다. 링크만 지우고 가리키는 파일은 그대로 둡니다. 모델을 다시 받기 전에는 문서를 변환할 수 없습니다.`)
    : tr(`${r.dir} and what it holds are removed from this Mac. Documents cannot be converted until the model is downloaded again.`,
      `${r.dir}과(와) 그 안의 파일이 이 Mac에서 지워집니다. 모델을 다시 받기 전에는 문서를 변환할 수 없습니다.`);
  confirmBox(dl ? tr('Stop the download and remove it?', '다운로드를 멈추고 지울까요?') : tr(`Remove ${r.name}?`, `${r.name}을(를) 지울까요?`), text,
    [[tr('Cancel', '취소')], [tr('Remove', '지우기'), () => { delete OCRM.running[r.id]; post({ cmd: 'ocr_model_remove', id: r.id }); }, 'danger']]);
}
// the switch: on <-> off for a model that is there; without its files, on asks and downloads
function ocrmToggle(r) {
  if (OCRM.running[r.id]) return;
  if (r.state !== 'complete') return ocrmAskDownload(r);
  r.enabled = r.enabled === false;
  renderOcrModels();
  post({ cmd: 'ocr_enable', on: r.enabled });
}
// the answers of the app: `what` is running (with done and total), done, removed or error; the rest is the row
function onOcrModel(e) {
  const { ev, what, msg, code, done, total, link, ...row } = e;
  const i = OCRM.rows.findIndex((r) => r.id === row.id);
  if (i >= 0) OCRM.rows[i] = Object.assign(OCRM.rows[i], row);
  const id = row.id;
  if (what === 'running') OCRM.running[id] = { done: done || 0, total: total || row.bytes };
  else {
    delete OCRM.running[id];
    if (what === 'error') OCRM.failed[id] = ocrmFailure(e); else delete OCRM.failed[id];
  }
  renderOcrModels();
  if (what === 'removed') {
    setMsg(link ? tr('Removed the link; the files it pointed to are untouched.', '링크만 지웠습니다. 링크가 가리키던 파일은 그대로입니다.')
      : tr('The OCR model was removed.', 'OCR 모델을 지웠습니다.'), false);
  }
  if (OCR.open) post({ cmd: 'ocr_list' }); // the Documents panel says whether the model is there
}
