// ---------------------------------------------------------------- images in the chat
// An image is {mime, data (base64), w, h}. It is stored in the user message that carries it (`images` beside the text
// `content`, so a chat without images is kept and sent as it always was) and becomes an `image_url` part of the request
// in the app process (chat::api_messages). Before it is added, each image is drawn to a canvas: that applies the photo's
// orientation, reads what the server does not take (HEIC, WebP, TIFF, the first frame of a GIF) and scales it down to the
// server's largest area, so that saved chats stay small.

const IMG_MAX = 32;                 // images in one request when the server does not say (vision::MAX_IMAGES)
// the limit the server reports (`status.max_images`), else the one above
function imgMax() {
  const n = S.conn && S.conn.status && S.conn.status.max_images;
  return Number.isInteger(n) && n > 0 ? n : IMG_MAX;
}
const IMG_MAX_TOTAL = 64 << 20;     // all images of a request together: 86 MiB as base64, the server takes 96 MiB of request in all

// a queued or held message is its text, or {text, images} when it has images
const msgText = (m) => (typeof m === 'string' ? m : m.text);
const msgImages = (m) => (typeof m === 'string' ? [] : m.images);
const mkMsg = (text, images) => (images.length ? { text, images } : text);
const imageUrl = (im) => `data:${im.mime};base64,${im.data}`;

// every image the conversation holds or will send: sent, queued, held for a compaction, under the input
function imagesInUse() {
  const all = [];
  for (const m of S.history) if (m.role === 'user' && m.images) all.push(...m.images);
  for (const m of S.queue) all.push(...msgImages(m));
  if (S.pending) all.push(...msgImages(S.pending));
  return all.concat(S.draft);
}
// whether the loaded model takes images: true / false, or null while the server is not ready (not known yet)
function imageSupport() {
  const c = S.conn;
  return c && c.state === 'ready' && c.status ? c.status.images === true : null;
}
const isPicture = (f) => /^image\//.test(f.type) || /\.(png|jpe?g|heic|heif|webp|gif|tiff?|bmp)$/i.test(f.name || '');

const NO_VISION = () => tr('This model has no image part, so only text can be added.', '이 모델에는 이미지 기능이 없어 텍스트만 입력할 수 있어요.');
const NOT_READY = () => tr('Images can be added once the model is loaded.', '모델을 불러온 뒤에 이미지를 추가할 수 있어요.');
const ONLY_IMAGES = () => tr('Only images can be added, not other files.', '이미지만 추가할 수 있어요. 다른 파일은 추가할 수 없어요.');
const TOO_MANY = (room) => (room <= 0
  ? tr(`This chat already has ${imgMax()} images, the most the model takes at once. Remove one, or start a new chat.`,
    `이 대화에는 이미지가 이미 ${imgMax()}장 있어요. 한 번에 받을 수 있는 최대 수입니다. 하나를 지우거나 새 대화를 시작하세요.`)
  : tr(`Only ${room} more image${room > 1 ? 's' : ''} could be added: a chat can hold at most ${imgMax()}.`,
    `이미지를 ${room}장만 더 추가했어요. 한 대화에는 최대 ${imgMax()}장까지 넣을 수 있어요.`));
const TOO_BIG = () => tr('The images in this chat are too large together. Remove one, or start a new chat.',
  '이 대화의 이미지가 모두 합쳐 너무 커요. 하나를 지우거나 새 대화를 시작하세요.');

// add files (dropped, pasted or picked); what cannot be added is said in one notice, the typed text is never touched
async function addImages(files) {
  files = [...files];
  if (!files.length) return;
  const support = imageSupport();
  if (support !== true && !visionOffer()) { notice(support === false ? NO_VISION() : NOT_READY()); return; }
  const said = [];
  const pics = files.filter(isPicture);
  if (pics.length < files.length) said.push(ONLY_IMAGES());
  const room = imgMax() - imagesInUse().length;
  if (pics.length > room) said.push(TOO_MANY(Math.max(room, 0)));
  const take = pics.slice(0, Math.max(room, 0));
  S.encoding += take.length;
  renderDraft();
  for (const f of take) {
    try {
      const im = await encodeImage(f);
      if (imagesInUse().length >= imgMax()) said.push(TOO_MANY(0));
      else if (imagesInUse().reduce((n, x) => n + dataBytes(x.data), 0) + dataBytes(im.data) > IMG_MAX_TOTAL) said.push(TOO_BIG());
      else S.draft.push(im);
    } catch (e) {
      const name = f.name || tr('The picture', '사진');
      said.push(e.message === 'shape'
        ? tr(`${name} is too long and narrow for the model.`, `${name}은(는) 가로세로 비율이 너무 극단적이라 쓸 수 없어요.`)
        : tr(`${name} could not be read as an image.`, `${name}을(를) 이미지로 읽을 수 없어요.`));
    }
    S.encoding--;
    renderDraft();
  }
  if (said.length) notice([...new Set(said)].join(' '));
  input.focus();
  if (support !== true && S.draft.length) offerVision(); // they wait in the draft
}

// ---- the thumbnails above the input, the pictures in a sent message, the larger view
function thumb(im, onRemove) {
  const box = el('div', 'thumb');
  const img = el('img');
  img.src = imageUrl(im);
  img.alt = tr('Attached image', '첨부한 이미지');
  img.title = tr('Show larger', '크게 보기');
  img.onclick = () => showImage(im);
  box.append(img);
  if (onRemove) {
    const x = el('button', 'thumb-x', '✕');
    x.type = 'button';
    x.title = tr('Remove this image', '이 이미지 빼기');
    x.setAttribute('aria-label', x.title);
    x.onclick = onRemove;
    box.append(x);
  }
  return box;
}
function renderDraft() {
  const box = $('thumbs');
  box.innerHTML = '';
  S.draft.forEach((im, i) => box.append(thumb(im, () => { S.draft.splice(i, 1); renderDraft(); input.focus(); })));
  for (let i = 0; i < S.encoding; i++) box.append(el('div', 'thumb busy', '…'));
  const n = imagesInUse().length;
  if (n) box.append(el('span', 'thumbs-n dim', `${n} / ${imgMax()}`));
  box.classList.toggle('hidden', !S.draft.length && !S.encoding);
  renderAttach();
}
function imageStrip(images) {
  const row = el('div', 'msg-images');
  for (const im of images) row.append(thumb(im));
  return row;
}
function showImage(im) {
  $('lightbox-img').src = imageUrl(im);
  $('lightbox').classList.remove('hidden');
}
function closeImage() {
  $('lightbox').classList.add('hidden');
  $('lightbox-img').removeAttribute('src');
}
$('lightbox').addEventListener('click', closeImage);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !$('lightbox').classList.contains('hidden')) { e.preventDefault(); e.stopImmediatePropagation(); closeImage(); }
}, true);

// the attach button is there only for a model that takes images
function renderAttach() {
  const b = $('attach');
  b.classList.toggle('hidden', imageSupport() !== true && !visionOffer());
  b.title = tr(`Add images (up to ${imgMax()} per chat) · answers are slower with images`, `이미지 추가 (대화당 최대 ${imgMax()}장) · 이미지가 있으면 답이 느려요`);
  b.setAttribute('aria-label', tr('Add images', '이미지 추가'));
}
$('attach').onclick = () => (imageSupport() === true ? $('file').click() : offerVision());
$('file').onchange = () => { const f = [...$('file').files]; $('file').value = ''; addImages(f); };

// pasted pictures (screenshots) and files
document.addEventListener('paste', (e) => {
  if (e.target !== input && e.target.closest && e.target.closest('input, textarea, select')) return;
  const files = [...((e.clipboardData && e.clipboardData.items) || [])].filter((i) => i.kind === 'file').map((i) => i.getAsFile()).filter(Boolean);
  if (!files.length) return;
  e.preventDefault();
  if (files.some(isPicture)) return addImages(files);
  const text = e.clipboardData.getData('text/plain');
  if (text) document.execCommand('insertText', false, text);
  notice(imageSupport() === false ? NO_VISION() : ONLY_IMAGES());
});
// dropped files: shown on the input while dragging over the window; also keeps a drop from navigating the web view away
const hasFiles = (e) => [...((e.dataTransfer && e.dataTransfer.types) || [])].includes('Files');
document.addEventListener('dragenter', (e) => { if (hasFiles(e)) document.body.classList.add('dragging'); });
document.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); document.body.classList.add('dragging'); } });
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
document.addEventListener('drop', (e) => {
  document.body.classList.remove('dragging');
  if (!hasFiles(e)) return;
  e.preventDefault();
  addImages(e.dataTransfer.files);
});

// ---------------------------------------------------------------- image support for a model downloaded without it
// A published model whose folder has no `vision/` part gets it with `micrinf download --vision` (the app runs it like the
// model download: same panel, Pause and Resume). The running server reads the folder when it starts, so a restart, which
// the person asks for, follows. `S.conn.vision` is {state: ready | partial | missing, repo} for a published model, else null.

function visionPart() {
  const c = S.conn;
  return (c && c.state === 'ready' && c.vision) || null;
}
// images can be had here, after a download or a restart
const visionOffer = () => !!visionPart() && imageSupport() === false;

function startVisionDownload(repo) {
  S.dl = { state: 'running', t0: now(), b0: null, first_run: false, vision: true };
  post({ cmd: 'download', repo, vision: true });
}
function restartForImages() {
  if (S.busy) stopTurn();
  post({ cmd: 'restart_server' });
}
const VISION_TITLE = () => tr('Add image support', '비전 기능 추가');
const NOT_NOW = () => [tr('Not now', '나중에')];
// the dialog of the attach button, a dropped or pasted image and a sent draft that the model cannot read yet
function offerVision() {
  const v = visionPart();
  if (!v) return;
  if (S.dl && S.dl.state === 'running') { notice(tr('A download is running.', '다운로드 중입니다.')); return; }
  if (v.state === 'ready') {
    const busy = S.busy ? ' ' + tr('The reply in progress is stopped.', '진행 중인 답변은 멈춥니다.') : '';
    return confirmBox(VISION_TITLE(), tr('Images can be added after a restart.', '다시 시작하면 이미지를 넣을 수 있어요.') + busy,
      [NOT_NOW(), [tr('Restart', '다시 시작'), restartForImages, 'primary']]);
  }
  confirmBox(VISION_TITLE(), tr('Reading images needs the vision files (0.9 GB), downloaded once.', '이미지를 읽으려면 비전 파일(0.9GB)이 필요해요. 한 번만 받으면 됩니다.'),
    [NOT_NOW(), [tr('Download', '받기'), () => startVisionDownload(v.repo), 'primary']]);
}

// the progress, in the panel of a model download
function onVisionDownload(e, dl) {
  const L = e.label;
  if (e.state === 'running') {
    if (dl.b0 == null) { dl.b0 = e.done; dl.t0 = now(); }
    const dt = now() - dl.t0, rate = dt > 2 ? (e.done - dl.b0) / dt : 0;
    let t = `${gbs(e.done)} / ${gbs(e.total)}`;
    if (rate > 0) t += ` · ${(rate / 1e6).toFixed(0)} MB/s · ${tr('about', '약')} ${secs((e.total - e.done) / rate)} ${tr('left', '남음')}`;
    panel(tr('Downloading the vision files', '비전 파일 받는 중'), tr(`to ${e.dest}`, `저장 위치 ${e.dest}`), null,
      [[tr('Pause', '일시 정지'), () => post({ cmd: 'cancel_download' })]], { frac: e.total ? e.done / e.total : 0, text: t });
  } else if (e.state === 'done') {
    const running = S.conn && S.conn.state === 'ready' && S.conn.model_label === L;
    panel(tr('Image support added', '비전 기능을 추가했어요'),
      running ? tr('Images can be added after a restart.', '다시 시작하면 이미지를 넣을 수 있어요.') : tr(`The ${L} model reads images from its next start.`, `${L} 모델은 다음 시작부터 이미지를 읽습니다.`),
      null, running ? [[tr('Later', '나중에'), closeDl], [tr('Restart', '다시 시작'), () => { closeDl(); restartForImages(); }, 'primary']] : [[tr('Close', '닫기'), closeDl]],
      { frac: 1, text: gbs(e.done) });
  } else {
    const paused = e.state === 'paused';
    panel(paused ? tr('Download paused', '다운로드 일시 정지') : tr('Download failed', '다운로드 실패'),
      paused ? tr('Resume continues where it stopped.', '이어서 다운로드하면 멈춘 곳부터 받습니다.') : '⚠ ' + (e.msg || tr('the download failed', '다운로드에 실패했습니다')),
      e.log, [[tr('Close', '닫기'), closeDl], [tr('Resume download', '이어서 다운로드'), () => startVisionDownload(e.repo), 'primary']]);
  }
}

// Settings › Model: beside the name of a downloaded published model, a quiet mark when it reads images, else the action
function visionTag(m, onStart) {
  if (!m.downloaded || m.other || !m.vision) return null;
  if (m.vision === 'ready') return el('span', 'tag', tr('images', '이미지'));
  const b = el('button', 'link vision-add', tr('+ images', '+ 이미지'));
  b.type = 'button';
  b.title = `${VISION_TITLE()}: ` + tr('download the vision files (0.9 GB), once', '비전 파일(0.9GB) 받기, 한 번만');
  b.onclick = (ev) => {
    ev.stopPropagation();
    if (S.dl && S.dl.state === 'running') { setMsg(tr('A download is running.', '다운로드 중입니다.'), true); return; }
    confirmBox(VISION_TITLE(), tr('Reading images needs the vision files (0.9 GB), downloaded once.', '이미지를 읽으려면 비전 파일(0.9GB)이 필요해요. 한 번만 받으면 됩니다.'),
      [NOT_NOW(), [tr('Download', '받기'), () => { startVisionDownload(m.repo); closeSettings(); }, 'primary']]);
  };
  return b;
}
