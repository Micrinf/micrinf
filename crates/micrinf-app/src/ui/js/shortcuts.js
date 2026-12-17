// The global shortcuts (quick panel, capture and ask), written as hotkey.rs reads them ("alt+shift+Space"). A click on
// the keys records new ones: the app releases both shortcuts meanwhile, so that pressing one reaches this page.
const SHORTCUTS = {
  quick: { field: 'quick_shortcut', box: 's-quick', value: '', default: 'alt+shift+Space' },
  capture: { field: 'capture_shortcut', box: 's-cap', value: '', default: 'alt+shift+Digit4' },
};
let recording = null; // the shortcut being recorded
const KEY_NAMES = { Equal: '=', Minus: '-', BracketRight: ']', BracketLeft: '[', Quote: "'", Semicolon: ';', Backslash: '\\', Comma: ',', Slash: '/', Period: '.', Backquote: '`', Space: 'Space' };
function shortcutKey(code) {
  const m = /^(?:Key([A-Z])|Digit([0-9])|(F(?:[1-9]|1[0-2])))$/.exec(code);
  return m ? m[1] || m[2] || m[3] : KEY_NAMES[code];
}
function shortcutLabel(v) {
  const parts = v.split('+'), code = parts.pop();
  return [['ctrl', '⌃'], ['alt', '⌥'], ['shift', '⇧'], ['cmd', '⌘']].filter(([m]) => parts.includes(m)).map(([, s]) => s).join('') + (shortcutKey(code) || code);
}
function showShortcut(sc) {
  const on = $(sc.box).checked, key = $(sc.box + '-key');
  key.textContent = recording === sc ? tr('Press the keys… (Esc: cancel)', '키를 누르세요… (Esc: 취소)') : shortcutLabel(sc.value);
  key.disabled = !on;
  $(sc.box + '-default').disabled = !on || sc.value === sc.default;
}
function fillShortcuts(s) {
  recordShortcut(null);
  for (const sc of Object.values(SHORTCUTS)) {
    sc.value = s[sc.field] || sc.default;
    $(sc.box).checked = !!s[sc.field];
    showShortcut(sc);
  }
}
// the shortcuts as the settings keep them (empty: off)
function readShortcuts() {
  return Object.fromEntries(Object.values(SHORTCUTS).map((sc) => [sc.field, $(sc.box).checked ? sc.value : '']));
}
function recordShortcut(sc) {
  if (recording === sc) return;
  const was = recording;
  recording = sc;
  post({ cmd: 'quick_record', on: !!sc });
  for (const x of [was, sc]) if (x) showShortcut(x);
}
function onShortcutKey(e) {
  if (!recording) return;
  const sc = recording, key = $(sc.box + '-key');
  e.preventDefault();
  e.stopImmediatePropagation();
  if (e.key === 'Escape') return recordShortcut(null);
  if (!shortcutKey(e.code)) return; // a modifier alone, or a key that cannot be used
  if (!(e.metaKey || e.ctrlKey || e.altKey || /^F\d/.test(e.code))) {
    key.textContent = tr('Add ⌘, ⌃ or ⌥…', '⌘, ⌃, ⌥ 중 하나와 함께…');
    return;
  }
  const value = [e.ctrlKey && 'ctrl', e.altKey && 'alt', e.shiftKey && 'shift', e.metaKey && 'cmd', e.code].filter(Boolean).join('+');
  const other = Object.values(SHORTCUTS).find((o) => o !== sc && $(o.box).checked && o.value === value);
  if (other) {
    key.textContent = tr('Already used by the other shortcut', '다른 단축키와 같습니다');
    return;
  }
  sc.value = value;
  recordShortcut(null);
  settingsChanged();
}
document.addEventListener('keydown', onShortcutKey, true);
window.addEventListener('blur', () => recordShortcut(null));
// a click anywhere else ends the recording too (Save and Close must find the shortcuts registered again)
document.addEventListener('mousedown', (e) => { if (!recording || e.target !== $(recording.box + '-key')) recordShortcut(null); }, true);
for (const sc of Object.values(SHORTCUTS)) {
  $(sc.box + '-key').addEventListener('click', () => recordShortcut(recording === sc ? null : sc));
  $(sc.box + '-default').addEventListener('click', () => { recordShortcut(null); sc.value = sc.default; showShortcut(sc); settingsChanged(); });
  $(sc.box).addEventListener('change', () => { recordShortcut(null); showShortcut(sc); });
}
