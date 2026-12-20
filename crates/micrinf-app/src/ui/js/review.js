// ---------------------------------------------------------------- Documents (OCR): one document next to its page
// Left: the page picture with the regions drawn over it, in a colour per kind, with their reading order. Right: the
// Markdown of the regions in reading order, each one a block of its own. A box and its block belong together: a click
// on a box selects its text, a click on a block selects its box, and hovering one lights the other.

// the model's labels in the six kinds the page draws
function regionKind(label) {
  const l = String(label || '').toLowerCase();
  if (/figure_title|caption/.test(l)) return 'text'; // (the caption of a picture or table is text)
  if (/title/.test(l)) return 'title';
  if (/table/.test(l)) return 'table';
  if (/formula|equation/.test(l)) return 'formula';
  if (/image|picture|figure|chart|seal/.test(l)) return 'picture';
  if (/text|paragraph|abstract|content|reference|footnote/.test(l)) return 'text';
  return 'other';
}
const REGION_KIND_NAME = () => ({
  text: tr('Text', '본문'), title: tr('Title', '제목'), table: tr('Table', '표'), formula: tr('Formula', '수식'),
  picture: tr('Picture', '그림'), other: tr('Other', '기타'),
});

// A document takes the main area from the chat (which stays as it was: its draft in the input and its scroll are kept
// and put back); the panel stays for choosing another one.
function openDoc(id) {
  if (OCR.id == null) {
    const m = $('scroll');
    OCR.chat = { top: m.scrollTop, bottom: m.scrollHeight - m.scrollTop - m.clientHeight < 40 };
  }
  OCR.id = id; OCR.doc = null; OCR.md = ''; OCR.page = 0; OCR.sel = null; OCR.failed = null;
  document.body.classList.add('docs-review');
  $('docs-review').classList.remove('hidden');
  post({ cmd: 'ocr_open', id });
  docsView();
  renderDocs();
  renderReview();
}
// back to the chat (the panel stays as it is)
function closeReview() {
  if (OCR.id == null) return;
  OCR.id = null; OCR.doc = null; OCR.sel = null;
  document.body.classList.remove('docs-review', 'drag-docs');
  $('docs-review').classList.add('hidden');
  const m = $('scroll'), c = OCR.chat;
  if (c) m.scrollTop = c.bottom ? m.scrollHeight : c.top; // (a chat that was at its end follows what came meanwhile)
  OCR.chat = null;
  docsView();
  if (OCR.open) { OCR.listJson = ''; renderDocs(); post({ cmd: 'ocr_list' }); }
  input.focus();
}
function onDocLoaded(e) {
  if (e.id !== OCR.id) return;
  if (e.error) OCR.failed = tr('The document cannot be read (it may have been deleted): ', '문서를 읽을 수 없습니다 (삭제되었을 수 있습니다): ') + e.error;
  else {
    OCR.doc = e.doc; OCR.md = e.markdown || ''; OCR.failed = null;
    if (OCR.pendingPage && OCR.doc.pages.length) OCR.page = Math.min(OCR.pendingPage, OCR.doc.pages.length) - 1;
    OCR.pendingPage = 0;
  }
  renderReview();
}
const reviewEntry = () => OCR.list.find((d) => d.id === OCR.id) || {};
const curPage = () => (OCR.doc && OCR.doc.pages[OCR.page]) || null;
function gotoPage(n) {
  if (!OCR.doc || n < 0 || n >= OCR.doc.pages.length || n === OCR.page) return;
  OCR.page = n; OCR.sel = null;
  renderReview();
}

// ---- pictures: the page is not allowed to read the disk, the app sends a picture of the document as a data: URL
function ocrImage(img, path) {
  img.dataset.src = path;
  const url = OCR.imgs.get(`${OCR.id}/${path}`);
  if (url) { img.src = url; return; }
  img.removeAttribute('src');
  post({ cmd: 'ocr_image', id: OCR.id, path });
}
function onImageLoaded(e) {
  const key = `${e.id}/${e.path}`;
  if (e.url) { if (OCR.imgs.size > 40) OCR.imgs.delete(OCR.imgs.keys().next().value); OCR.imgs.set(key, e.url); }
  if (e.id !== OCR.id) return;
  for (const img of $('docs-review').querySelectorAll('img[data-src]')) {
    if (img.dataset.src !== e.path) continue;
    if (e.url) img.src = e.url; else img.alt = tr('(picture not available)', '(그림을 볼 수 없습니다)');
  }
}

// ---- the markdown of one region: our own renderer for Markdown, a short whitelist for the HTML the reader writes
// (tables, and pictures as <img src="imgs/…">): nothing else of it is kept, nothing runs
const KEEP_TAGS = new Set(['TABLE', 'THEAD', 'TBODY', 'TFOOT', 'TR', 'TD', 'TH', 'CAPTION', 'BR', 'P', 'B', 'I', 'STRONG', 'EM', 'SUP', 'SUB', 'SPAN', 'DIV']);
const IMG_PATH = /^imgs\/[A-Za-z0-9_.-]+$/;
function cleanHtml(node, into) {
  for (const c of node.childNodes) {
    if (c.nodeType === Node.TEXT_NODE) { into.append(document.createTextNode(c.textContent)); continue; }
    if (c.nodeType !== Node.ELEMENT_NODE) continue;
    if (c.tagName === 'IMG') {
      const src = c.getAttribute('src') || '';
      if (IMG_PATH.test(src)) { const img = el('img', 'rv-pic'); ocrImage(img, src); into.append(img); }
      continue;
    }
    if (!KEEP_TAGS.has(c.tagName)) { cleanHtml(c, into); continue; } // an unknown tag: its text stays, the tag goes
    const e = document.createElement(c.tagName);
    if (c.tagName === 'TD' || c.tagName === 'TH') {
      for (const a of ['rowspan', 'colspan']) if (/^\d{1,3}$/.test(c.getAttribute(a) || '')) e.setAttribute(a, c.getAttribute(a));
    }
    cleanHtml(c, e);
    into.append(e);
  }
}
// `![alt](imgs/…)` alone (the alt text has its brackets and backslashes escaped); the alt text without the escapes
const PIC_ONLY = /^!\[((?:[^\]\\]|\\.)*)\]\((imgs\/[A-Za-z0-9_.-]+)\)$/;
function regionContent(r) {
  const box = el('div', 'rv-content');
  const src = (r.markdown || '').trim();
  const kind = regionKind(r.label);
  const pic = (path, alt) => { const img = el('img', 'rv-pic'); ocrImage(img, path); if (alt) { img.alt = alt; img.title = alt; } return img; };
  const only = src.match(PIC_ONLY);
  if (only) {
    box.append(pic(only[2], only[1].replace(/\\(.)/g, '$1')));
  } else if (/<\/?[a-z][^>]*>/i.test(src)) {
    const wrap = el('div', kind === 'table' ? 'table-wrap' : null);
    cleanHtml(new DOMParser().parseFromString(src, 'text/html').body, wrap);
    box.append(wrap);
  } else if (kind === 'formula') {
    box.append(el('pre', 'rv-formula', src));
  } else if (src) {
    box.innerHTML = md(src);
  }
  if (r.image && !box.querySelector('img')) box.append(pic(r.image));
  return box;
}

// ---- the view
// a region is in the Markdown when it has text of its own there (the pictures, tables and captions have no reading
// number but are in it); the stitched box of a text has a number and no text of its own
const inMarkdown = (r) => typeof r.markdown === 'string' && r.markdown.trim() !== '';
const counted = (r) => r.order != null || inMarkdown(r);
function renderReview() {
  const e = reviewEntry();
  $('rv-name').textContent = e.name || '';
  const right = $('rv-right'), boxes = $('rv-boxes');
  right.textContent = ''; boxes.textContent = '';
  const page = curPage();
  // a Markdown file kept as it is has no pages: its Markdown alone, rendered at the full width
  const mdOnly = !!OCR.doc && OCR.doc.pages.length === 0;
  $('docs-review').classList.toggle('rv-mdonly', mdOnly);
  if (mdOnly) {
    $('rv-nav').classList.add('hidden');
    $('rv-copy').disabled = false; $('rv-reveal').disabled = false;
    right.append(el('div', 'rv-md answer'));
    right.firstChild.innerHTML = md(OCR.md);
    return;
  }
  $('rv-nav').classList.toggle('hidden', !OCR.doc || OCR.doc.pages.length < 2);
  for (const b of ['rv-copy', 'rv-reveal']) $(b).disabled = !OCR.doc;
  $('rv-info').textContent = '';
  if (!page) {
    $('rv-img').removeAttribute('src');
    right.append(el('div', 'rv-msg' + (OCR.failed ? ' bad' : ''), OCR.failed || tr('Loading…', '불러오는 중…')));
    return;
  }
  const n = OCR.doc.pages.length;
  $('rv-pos').textContent = tr(`Page ${OCR.page + 1} of ${n}`, `${OCR.page + 1} / ${n}쪽`);
  $('rv-prev').disabled = OCR.page === 0;
  $('rv-next').disabled = OCR.page >= n - 1;
  ocrImage($('rv-img'), page.image);
  fitStage();
  const W = page.width, H = page.height;
  const names = REGION_KIND_NAME();
  // the regions are in reading order: the number of a box is its place among those that are in the Markdown
  const num = new Map();
  for (const r of page.regions) if (counted(r)) num.set(r.id, num.size + 1);
  for (const r of page.regions) {
    const [x1, y1, x2, y2] = r.bbox;
    const kind = regionKind(r.label);
    const b = el('div', `rg k-${kind}` + (counted(r) ? '' : ' skip'));
    b.style.cssText = `left:${(x1 / W) * 100}%;top:${(y1 / H) * 100}%;width:${((x2 - x1) / W) * 100}%;height:${((y2 - y1) / H) * 100}%;` +
      `z-index:${1000 - Math.min(999, Math.floor(((x2 - x1) * (y2 - y1)) / (W * H) * 1000))}`;
    b.dataset.r = r.id;
    b.title = regionTitle(r, names, num.get(r.id));
    if (counted(r)) b.append(el('span', 'rg-n', String(num.get(r.id))));
    boxes.append(b);
  }
  const ordered = page.regions.filter(inMarkdown);
  for (const r of ordered) {
    const blk = el('div', `blk k-${regionKind(r.label)}`);
    blk.dataset.r = r.id;
    blk.append(regionContent(r));
    right.append(blk);
  }
  const left = page.regions.filter((r) => !counted(r));
  if (!ordered.length) right.append(el('div', 'rv-msg', tr('No text on this page.', '이 페이지에는 글이 없습니다.')));
  if (left.length) {
    right.append(el('div', 'rv-left-out', tr('Left out of the Markdown: ', 'Markdown에서 제외: ') +
      [...new Set(left.map((r) => r.label))].join(', ')));
  }
  applySelection(false);
}
function regionTitle(r, names, n) {
  const bits = [names[regionKind(r.label)] + (r.label && regionKind(r.label) === 'other' ? ` (${r.label})` : '')];
  bits.push(n != null ? tr(`reading order ${n}`, `읽기 순서 ${n}`) : tr('not in the Markdown', 'Markdown에 없음'));
  if (typeof r.score === 'number') bits.push(r.score.toFixed(3));
  return bits.join(' · ');
}
// the stage is the page picture at the size that fits the pane (the boxes are in percent of it)
function fitStage() {
  const page = curPage();
  const pane = $('rv-left');
  if (!page) return;
  const pad = 16, aw = pane.clientWidth - pad, ah = pane.clientHeight - pad;
  if (aw <= 0 || ah <= 0) return;
  const k = Math.min(aw / page.width, ah / page.height);
  const st = $('rv-stage');
  st.style.width = `${Math.floor(page.width * k)}px`;
  st.style.height = `${Math.floor(page.height * k)}px`;
}
new ResizeObserver(fitStage).observe($('rv-left'));

// ---- box and block belong together
function regionEls(id) {
  return $('docs-review').querySelectorAll(`[data-r="${CSS.escape(String(id))}"]`);
}
function applySelection(scroll) {
  for (const x of $('docs-review').querySelectorAll('.sel')) x.classList.remove('sel');
  const page = curPage();
  const r = page && OCR.sel != null ? page.regions.find((q) => String(q.id) === String(OCR.sel)) : null;
  $('rv-info').textContent = r ? regionTitle(r, REGION_KIND_NAME(), regionNumber(r)) : '';
  if (!r) return;
  for (const x of regionEls(r.id)) x.classList.add('sel');
  if (scroll) {
    const blk = $('rv-right').querySelector(`.blk[data-r="${CSS.escape(String(r.id))}"]`);
    if (blk) blk.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
}
// the reading number of a region of the page in view (its place among the regions that are in the Markdown)
function regionNumber(r) {
  const page = curPage();
  if (!page || !counted(r)) return null;
  return page.regions.filter(counted).findIndex((q) => q.id === r.id) + 1;
}
function selectRegion(id, scroll) {
  OCR.sel = id;
  applySelection(scroll);
}
function hover(e, on) {
  const t = e.target.closest && e.target.closest('[data-r]');
  if (!t) return;
  for (const x of regionEls(t.dataset.r)) x.classList.toggle('hot', on);
}
$('rv-boxes').addEventListener('click', (e) => {
  const b = e.target.closest('.rg');
  if (b) { e.stopPropagation(); selectRegion(b.dataset.r, true); }
});
$('rv-stage').addEventListener('click', () => { OCR.sel = null; applySelection(false); });
$('rv-right').addEventListener('click', (e) => {
  if (e.target.closest('a')) return;
  const b = e.target.closest('.blk');
  if (b && !String(window.getSelection())) selectRegion(b.dataset.r, false);
});
for (const id of ['rv-boxes', 'rv-right']) {
  $(id).addEventListener('mouseover', (e) => hover(e, true));
  $(id).addEventListener('mouseout', (e) => hover(e, false));
}

$('rv-back').onclick = closeReview;
$('rv-prev').onclick = () => gotoPage(OCR.page - 1);
$('rv-next').onclick = () => gotoPage(OCR.page + 1);
$('rv-copy').onclick = (e) => copyWithFeedback(e.currentTarget, OCR.md);
$('rv-reveal').onclick = () => post({ cmd: 'ocr_reveal', id: OCR.id });
$('rv-delete').onclick = () => { const d = reviewEntry(); if (d.id) askDelete(d); };
