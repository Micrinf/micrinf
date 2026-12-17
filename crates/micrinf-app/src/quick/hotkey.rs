//! The global shortcuts (the quick panel's and the capture panel's) via Carbon `RegisterEventHotKey` (no Accessibility
//! permission required).
//!
//! A shortcut is written as its modifiers and the key's `KeyboardEvent.code`, e.g. `alt+shift+Space`; empty = off.
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::OnceLock;

const K_EVENT_CLASS_KEYBOARD: u32 = u32::from_be_bytes(*b"keyb");
const K_EVENT_HOTKEY_PRESSED: u32 = 5;
const CMD_KEY: u32 = 1 << 8;
const SHIFT_KEY: u32 = 1 << 9;
const OPTION_KEY: u32 = 1 << 11;
const CONTROL_KEY: u32 = 1 << 12;
const HOTKEY_SIG: u32 = u32::from_be_bytes(*b"MICR");
/// `kEventParamDirectObject` and `typeEventHotKeyID`: the id of the hotkey an event is about.
const K_EVENT_PARAM_DIRECT_OBJECT: u32 = u32::from_be_bytes(*b"----");
const TYPE_EVENT_HOTKEY_ID: u32 = u32::from_be_bytes(*b"hkid");

#[repr(C)]
struct EventTypeSpec {
    event_class: u32,
    event_kind: u32,
}

#[repr(C)]
struct EventHotKeyID {
    signature: u32,
    id: u32,
}

type EventHandlerProc = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i32;

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    fn GetApplicationEventTarget() -> *mut c_void;
    fn InstallEventHandler(
        target: *mut c_void,
        handler: EventHandlerProc,
        num_types: u32,
        list: *const EventTypeSpec,
        user_data: *mut c_void,
        out_ref: *mut *mut c_void,
    ) -> i32;
    fn RegisterEventHotKey(
        hot_key_code: u32,
        hot_key_modifiers: u32,
        hot_key_id: EventHotKeyID,
        target: *mut c_void,
        options: u32,
        out_ref: *mut *mut c_void,
    ) -> i32;
    fn UnregisterEventHotKey(hot_key: *mut c_void) -> i32;
    fn GetEventParameter(
        event: *mut c_void,
        name: u32,
        desired_type: u32,
        actual_type: *mut u32,
        buffer_size: usize,
        actual_size: *mut usize,
        data: *mut c_void,
    ) -> i32;
}

/// The two shortcuts: each has its own registration, and its number is the hotkey id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// the quick panel (text selected in any app)
    Quick = 1,
    /// capture an area of the screen and ask about it
    Capture = 2,
}

impl Slot {
    /// The name the page knows it by.
    pub fn name(self) -> &'static str {
        match self {
            Slot::Quick => "quick",
            Slot::Capture => "capture",
        }
    }
}

/// The shortcut of a new installation.
pub const DEFAULT: &str = "alt+shift+Space";
/// The capture shortcut of a new installation: ⌥⇧4 (⌘⇧4 is the system's own screenshot).
pub const DEFAULT_CAPTURE: &str = "alt+shift+Digit4";

/// What is wrong with a pair of shortcuts (each off, or a usable one), if anything: they may not be equal.
pub fn check_pair(quick: &str, capture: &str) -> Option<&'static str> {
    (!quick.is_empty() && quick == capture).then_some("must differ from the quick panel's shortcut")
}

/// `KeyboardEvent.code`, macOS virtual key code, label.
#[rustfmt::skip]
const KEYS: &[(&str, u32, &str)] = &[
    ("KeyA", 0, "A"), ("KeyS", 1, "S"), ("KeyD", 2, "D"), ("KeyF", 3, "F"), ("KeyH", 4, "H"), ("KeyG", 5, "G"),
    ("KeyZ", 6, "Z"), ("KeyX", 7, "X"), ("KeyC", 8, "C"), ("KeyV", 9, "V"), ("KeyB", 11, "B"), ("KeyQ", 12, "Q"),
    ("KeyW", 13, "W"), ("KeyE", 14, "E"), ("KeyR", 15, "R"), ("KeyY", 16, "Y"), ("KeyT", 17, "T"), ("KeyO", 31, "O"),
    ("KeyU", 32, "U"), ("KeyI", 34, "I"), ("KeyP", 35, "P"), ("KeyL", 37, "L"), ("KeyJ", 38, "J"), ("KeyK", 40, "K"),
    ("KeyN", 45, "N"), ("KeyM", 46, "M"),
    ("Digit1", 18, "1"), ("Digit2", 19, "2"), ("Digit3", 20, "3"), ("Digit4", 21, "4"), ("Digit5", 23, "5"),
    ("Digit6", 22, "6"), ("Digit7", 26, "7"), ("Digit8", 28, "8"), ("Digit9", 25, "9"), ("Digit0", 29, "0"),
    ("Equal", 24, "="), ("Minus", 27, "-"), ("BracketRight", 30, "]"), ("BracketLeft", 33, "["), ("Quote", 39, "'"),
    ("Semicolon", 41, ";"), ("Backslash", 42, "\\"), ("Comma", 43, ","), ("Slash", 44, "/"), ("Period", 47, "."),
    ("Backquote", 50, "`"), ("Space", 49, "Space"),
    ("F1", 122, "F1"), ("F2", 120, "F2"), ("F3", 99, "F3"), ("F4", 118, "F4"), ("F5", 96, "F5"), ("F6", 97, "F6"),
    ("F7", 98, "F7"), ("F8", 100, "F8"), ("F9", 101, "F9"), ("F10", 109, "F10"), ("F11", 103, "F11"),
    ("F12", 111, "F12"),
];
const MODIFIERS: &[(&str, u32, &str)] =
    &[("ctrl", CONTROL_KEY, "⌃"), ("alt", OPTION_KEY, "⌥"), ("shift", SHIFT_KEY, "⇧"), ("cmd", CMD_KEY, "⌘")];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shortcut {
    key: u32,
    modifiers: u32,
    label: &'static str,
}

/// `None` unless the text is one known key with ⌘, ⌃ or ⌥ (a function key needs none): a plain key would be taken from
/// every app.
fn parse(text: &str) -> Option<Shortcut> {
    let (mods, code) = text.rsplit_once('+').unwrap_or(("", text));
    let &(_, key, label) = KEYS.iter().find(|k| k.0 == code)?;
    let mut modifiers = 0;
    for m in mods.split('+').filter(|m| !m.is_empty()) {
        modifiers |= MODIFIERS.iter().find(|x| x.0 == m)?.1;
    }
    let function_key = code.len() > 1 && code.starts_with('F');
    (function_key || modifiers & (CMD_KEY | CONTROL_KEY | OPTION_KEY) != 0).then_some(Shortcut {
        key,
        modifiers,
        label,
    })
}

/// Off (empty) or a usable shortcut.
pub fn valid(text: &str) -> bool {
    text.is_empty() || parse(text).is_some()
}

/// As macOS writes it, e.g. `⌥⇧Space`; empty when off or not valid.
pub fn label(text: &str) -> String {
    let Some(s) = parse(text) else { return String::new() };
    let mods: String = MODIFIERS.iter().filter(|m| s.modifiers & m.1 != 0).map(|m| m.2).collect();
    mods + s.label
}

static CALLBACK: OnceLock<Box<dyn Fn(Slot) + Send + Sync>> = OnceLock::new();

thread_local! {
    /// the registered hotkeys by slot (main thread; null: none)
    static REGISTERED: [Cell<*mut c_void>; 2] =
        const { [Cell::new(std::ptr::null_mut()), Cell::new(std::ptr::null_mut())] };
}

unsafe extern "C" fn on_hotkey(_next: *mut c_void, event: *mut c_void, _user_data: *mut c_void) -> i32 {
    let mut id = EventHotKeyID { signature: 0, id: 0 };
    // SAFETY: `event` is the hotkey event Carbon passes to the handler; `id` is a plain struct of the size given.
    let got = unsafe {
        GetEventParameter(
            event,
            K_EVENT_PARAM_DIRECT_OBJECT,
            TYPE_EVENT_HOTKEY_ID,
            std::ptr::null_mut(),
            std::mem::size_of::<EventHotKeyID>(),
            std::ptr::null_mut(),
            (&mut id as *mut EventHotKeyID).cast(),
        )
    };
    let slot = match id.id {
        1 => Slot::Quick,
        2 => Slot::Capture,
        _ => return 0,
    };
    if let (0, HOTKEY_SIG, Some(cb)) = (got, id.signature, CALLBACK.get()) {
        cb(slot);
    }
    0
}

/// Installs the handler that calls `on_press`; [`set`] then chooses the keys. Once, on the main thread.
pub fn install(on_press: impl Fn(Slot) + Send + Sync + 'static) -> bool {
    if CALLBACK.set(Box::new(on_press)).is_err() {
        return true;
    }
    let spec = EventTypeSpec { event_class: K_EVENT_CLASS_KEYBOARD, event_kind: K_EVENT_HOTKEY_PRESSED };
    let mut handler_ref: *mut c_void = std::ptr::null_mut();
    // SAFETY: GetApplicationEventTarget returns the process-wide Carbon target on the main thread;
    // `spec` is valid for the duration of `InstallEventHandler` and `on_hotkey` is a static C callback.
    unsafe {
        let target = GetApplicationEventTarget();
        InstallEventHandler(target, on_hotkey, 1, &spec, std::ptr::null_mut(), &mut handler_ref) == 0
    }
}

/// Replaces the registered shortcut of `slot` (empty: none). False when the text is not valid or macOS refuses it; then
/// no shortcut is registered for the slot. On the main thread.
pub fn set(slot: Slot, text: &str) -> bool {
    let old = REGISTERED.with(|r| r[slot as usize - 1].replace(std::ptr::null_mut()));
    if !old.is_null() {
        // SAFETY: `old` came from RegisterEventHotKey and is released once.
        unsafe { UnregisterEventHotKey(old) };
    }
    if text.is_empty() {
        return true;
    }
    let Some(s) = parse(text) else { return false };
    let mut hotkey_ref: *mut c_void = std::ptr::null_mut();
    // SAFETY: the target is the process-wide Carbon target; `hotkey_ref` receives the new reference.
    let status = unsafe {
        let id = EventHotKeyID { signature: HOTKEY_SIG, id: slot as u32 };
        RegisterEventHotKey(s.key, s.modifiers, id, GetApplicationEventTarget(), 0, &mut hotkey_ref)
    };
    if status == 0 {
        REGISTERED.with(|r| r[slot as usize - 1].set(hotkey_ref));
    }
    status == 0
}

#[cfg(test)]
mod tests {
    use super::{
        check_pair, label, parse, valid, CMD_KEY, CONTROL_KEY, DEFAULT, DEFAULT_CAPTURE, KEYS, OPTION_KEY, SHIFT_KEY,
    };

    #[test]
    fn reads_and_names_shortcuts() {
        let d = parse(DEFAULT).unwrap();
        assert_eq!((d.key, d.modifiers), (49, OPTION_KEY | SHIFT_KEY));
        assert_eq!(label(DEFAULT), "⌥⇧Space");
        let k = parse("ctrl+cmd+KeyK").unwrap();
        assert_eq!((k.key, k.modifiers), (40, CONTROL_KEY | CMD_KEY));
        assert_eq!(label("ctrl+cmd+KeyK"), "⌃⌘K");
        assert_eq!(label("F5"), "F5");
    }

    #[test]
    fn refuses_keys_that_typing_needs() {
        assert!(valid("") && valid(DEFAULT) && valid("F5"));
        for bad in ["KeyA", "shift+KeyA", "Space", "alt+", "alt+Nope", "hyper+KeyA", "+"] {
            assert!(!valid(bad), "{bad}");
        }
        assert_eq!(label(""), "");
    }

    #[test]
    fn the_capture_shortcut_and_the_pair() {
        let c = parse(DEFAULT_CAPTURE).unwrap();
        assert_eq!((c.key, c.modifiers), (21, OPTION_KEY | SHIFT_KEY));
        assert_eq!(label(DEFAULT_CAPTURE), "⌥⇧4");
        assert!(valid(DEFAULT_CAPTURE) && valid("ctrl+cmd+Digit4"));
        // each may be off; two on may not be the same
        assert_eq!(check_pair(DEFAULT, DEFAULT_CAPTURE), None);
        assert_eq!(check_pair("", ""), None);
        assert_eq!(check_pair("", DEFAULT), None);
        assert_eq!(check_pair(DEFAULT, ""), None);
        assert!(check_pair(DEFAULT, DEFAULT).is_some());
    }

    #[test]
    fn every_key_is_listed_once() {
        for (i, a) in KEYS.iter().enumerate() {
            assert!(KEYS[i + 1..].iter().all(|b| a.0 != b.0 && a.1 != b.1), "{}", a.0);
        }
    }
}
