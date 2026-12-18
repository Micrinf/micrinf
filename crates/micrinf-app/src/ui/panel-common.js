const post = (o) => window.ipc.postMessage(JSON.stringify(o));
const $ = (id) => document.getElementById(id);

let rawOut = '';
let asked = null; // what rawOut answers: { index } or { request }
let turns = []; // what was asked and answered before it: [{ index or request, answer }]
let past = ''; // the same as shown above the answer
let reqId = 0; // the request shown; 0: none yet, or its id is still on the way
let busy = false; // the request button stops it meanwhile
let lastH = 0;
// the answer so far: its tokens (one event each) and when the first came
let nTok = 0, tFirst = 0;
let drawing = 0; // the timer of the next redraw of a growing answer
let ctx = null; // { prompt, max } in tokens, once the server tells

// `12.3 tok/s`, or '' while there is too little to measure
function speed() {
  const dt = (performance.now() - tFirst) / 1000;
  return nTok > 1 && dt > 0.2 ? `${((nTok - 1) / dt).toFixed(1)} tok/s` : '';
}

const num = (n) => n.toLocaleString('en-US');

// `1,234 + 567 / 64K`: input + output of the context size
function usage(out) {
  if (!ctx || !ctx.prompt) return '';
  const max = !ctx.max ? '' : ' / ' + (ctx.max % 1024 ? num(ctx.max) : ctx.max / 1024 + 'K');
  return `${num(ctx.prompt)} + ${num(out)}${max}`;
}

// A growing answer is drawn ten times a second at most: each time it is laid out whole, on the GPU that writes it.
function draw() {
  clearTimeout(drawing);
  drawing = 0;
  $('result').innerHTML = past + renderMd(rawOut);
  $('scroll').scrollTop = $('scroll').scrollHeight;
  if (rawOut.trim()) $('copy').classList.remove('hidden');
  if (busy) showRunning();
  syncHeight();
}

function showRunning() {
  const parts = [nTok ? speed() : '', usage(nTok)].filter(Boolean);
  $('status').textContent = t('loading') + (parts.length ? ` (${parts.join(' · ')})` : '');
}

function setBusy(on) {
  busy = on;
  $('send').textContent = t(on ? 'stop' : 'send');
  $('send').classList.toggle('stop', on);
}

function syncHeight() {
  requestAnimationFrame(() => {
    const h = Math.min(PANEL.maxHeight, Math.max(84, Math.ceil($('card').getBoundingClientRect().height)));
    if (h !== lastH) {
      lastH = h;
      post({ cmd: PANEL.resize, height: h });
    }
  });
}

// the top strip (not its buttons) moves the panel: the window follows the pointer's distance from where it went down
(() => {
  const top = document.querySelector('.top');
  if (!top) return;
  let from = null;
  top.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0 || ev.target.closest('button, input, a')) return;
    from = [ev.screenX, ev.screenY];
    top.setPointerCapture(ev.pointerId);
    post({ cmd: PANEL.drag, step: 'start' });
    ev.preventDefault();
  });
  top.addEventListener('pointermove', (ev) => {
    if (from) post({ cmd: PANEL.drag, step: 'to', dx: ev.screenX - from[0], dy: ev.screenY - from[1] });
  });
  const end = () => { from = null; };
  top.addEventListener('pointerup', end);
  top.addEventListener('pointercancel', end);
})();

function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderMd(src) {
  const blocks = src.split(/```([\s\S]*?)```/g);
  return blocks.map((part, i) => {
    if (i % 2 === 1) {
      const code = part.replace(/^[^\n]*\n/, '');
      return '<pre><code>' + esc(code) + '</code></pre>';
    }
    const lines = esc(part).split('\n');
    let html = '', inUl = false;
    for (const line of lines) {
      const m = line.match(/^\s*[-*]\s+(.*)$/);
      if (m) {
        if (!inUl) { html += '<ul>'; inUl = true; }
        html += '<li>' + inline(m[1]) + '</li>';
      } else {
        if (inUl) { html += '</ul>'; inUl = false; }
        if (line.trim() === '') html += '';
        else html += '<p>' + inline(line) + '</p>';
      }
    }
    if (inUl) html += '</ul>';
    return html;
  }).join('');
}

function inline(s) {
  return s
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
}

// the start of a request on the panel: the state and the answer area (the panel then asks the app); `more`: the
// request goes on from the answers so far, which stay above the new one
function startRun(what, more) {
  clearTimeout(drawing);
  drawing = 0;
  if (!more) {
    turns = [];
    past = '';
  } else if (rawOut.trim()) {
    turns.push({ ...asked, answer: rawOut });
    past += renderMd(rawOut);
  }
  // (a follow-up that failed or was stopped without an answer is not kept)
  past = past.replace(/<div class="more">[^<]*<\/div>$/, '');
  if (turns.length) past += `<div class="more">${esc(what.request)}</div>`;
  asked = what;
  rawOut = '';
  reqId = 0; // nothing more from the answer before
  nTok = 0;
  ctx = null;
  setBusy(true);
  $('result-wrap').classList.remove('hidden');
  $('result').innerHTML = past + `<span class="loading">${t('loading')}</span>`;
  $('scroll').scrollTop = $('scroll').scrollHeight;
  $('foot').classList.add('hidden');
  $('copy').classList.add('hidden');
  $('copy').textContent = t('copy');
  syncHeight();
}

$('copy').addEventListener('click', () => {
  if (!rawOut) return;
  post({ cmd: 'copy', text: rawOut });
  $('copy').textContent = t('copied');
  setTimeout(() => { $('copy').textContent = t('copy'); }, 1200);
});

// the events of a request (`run`, `start`, `context`, `text`, `done`, `error`); events of an earlier one are ignored
function onStream(ev) {
  if (ev.ev === 'run') {
    reqId = ev.id;
  } else if (ev.ev === 'error' && (ev.id === reqId || !ev.id)) {
    setBusy(false);
    clearTimeout(drawing);
    drawing = 0;
    $('result-wrap').classList.remove('hidden');
    const long = /maximum context length is (\d+) tokens.*resulted in (\d+) tokens/.exec(ev.msg || '');
    const msg = long ? t('tooLong')(num(+long[2]), num(+long[1])) : ev.msg || t('errDefault');
    $('result').innerHTML = past + `<div class="err">${esc(msg)}</div>`;
    $('foot').classList.add('hidden');
    syncHeight();
  } else if (!ev.id || ev.id !== reqId) {
    return;
  } else if (ev.ev === 'start') {
    $('foot').classList.remove('hidden');
    showRunning();
    syncHeight();
  } else if (ev.ev === 'context') {
    ctx = ev;
    if (busy) showRunning();
  } else if (ev.ev === 'text') {
    rawOut += ev.t || '';
    if (!nTok++) tFirst = performance.now();
    if (nTok === 1) draw();
    else if (!drawing) drawing = setTimeout(draw, 100);
  } else if (ev.ev === 'done') {
    setBusy(false);
    if (rawOut) draw();
    if (rawOut.trim()) $('ask').placeholder = t('askMore');
    // the keys stay in sight while a follow-up is typed (the placeholder goes away)
    $('foot-keys').textContent = rawOut.trim() ? t('askMore') : '';
    const v = ev.tok_s > 0 ? `${ev.tok_s.toFixed(1)} tok/s` : nTok ? speed() : '';
    ctx = { prompt: ev.prompt || (ctx && ctx.prompt), max: ev.max };
    const parts = [v, usage(ev.generated ?? nTok), ev.cancelled && t('stopped'), ev.finish === 'length' && t('truncated')];
    $('status').textContent = parts.filter(Boolean).join(' · ');
    $('foot').classList.remove('hidden');
    if (!rawOut && !past) $('result-wrap').classList.add('hidden');
    syncHeight();
  }
}
