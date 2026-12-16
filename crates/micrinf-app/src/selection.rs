//! Reads the currently selected text and its screen bounds via macOS Accessibility (AX) API,
//! falling back to synthetic `⌘C` + clipboard restore for apps (e.g. Chrome/Electron) that omit AX text.
use std::ffi::{c_char, c_void, CStr};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_app_kit::{NSPasteboard, NSPasteboardItem, NSPasteboardType, NSPasteboardTypeString, NSPasteboardWriting};
use objc2_foundation::{NSArray, NSData, NSString};

/// Characters from which a selection read through Accessibility is checked against a copy.
const LONG_SELECTION: usize = 300;
/// Info.plist `CFBundleIdentifier` (tools/bundle-macos-app.sh)
const BUNDLE_ID: &str = "io.github.micrinf.app";
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_AX_VALUE_CGRECT_TYPE: u32 = 3;
const K_CG_EVENT_SOURCE_STATE_PRIVATE: i32 = -1;
const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 1 << 20;
const K_VK_ANSI_C: u16 = 8;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFBooleanTrue: *const c_void;
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    fn CFRelease(cf: *const c_void);
    fn CFGetTypeID(cf: *const c_void) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFStringCreateWithCString(alloc: *const c_void, c_str: *const c_char, encoding: u32) -> *const c_void;
    fn CFDictionaryCreate(
        allocator: *const c_void,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> *const c_void;
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    static kAXTrustedCheckOptionPrompt: *const c_void;
    fn AXIsProcessTrusted() -> bool;
    fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
    fn AXUIElementCreateSystemWide() -> *const c_void;
    fn AXUIElementCopyAttributeValue(
        element: *const c_void,
        attribute: *const c_void,
        value: *mut *const c_void,
    ) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(
        element: *const c_void,
        attribute: *const c_void,
        parameter: *const c_void,
        result: *mut *const c_void,
    ) -> i32;
    fn AXValueGetValue(value: *const c_void, value_type: u32, value_ptr: *mut c_void) -> bool;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceCreate(state_id: i32) -> *const c_void;
    fn CGEventCreateKeyboardEvent(source: *const c_void, virtual_key: u16, key_down: bool) -> *const c_void;
    fn CGEventSetFlags(event: *const c_void, flags: u64);
    fn CGEventPost(tap: u32, event: *const c_void);
}

struct Cf(*const c_void);

impl Drop for Cf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: every Cf wraps an owned CoreFoundation object created/copied by CF/AX/CG APIs.
            unsafe { CFRelease(self.0) };
        }
    }
}

fn cf_str(s: &CStr) -> Cf {
    // SAFETY: `s` is a valid NUL-terminated C string; NULL allocator uses default.
    Cf(unsafe { CFStringCreateWithCString(std::ptr::null(), s.as_ptr(), K_CF_STRING_ENCODING_UTF8) })
}

fn read_cf_string(ptr: *const c_void) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is a valid non-null CFTypeRef, and a CFString is an NSString (toll-free bridged).
    unsafe {
        if CFGetTypeID(ptr) != CFStringGetTypeID() {
            return None;
        }
        Some((*ptr.cast::<NSString>()).to_string())
    }
}

#[derive(Debug, Clone)]
pub struct Capture {
    pub text: String,
    /// Selection bounding rect in AppKit screen coordinates `(x, y, width, height)` (bottom-left origin).
    pub rect: Option<(f64, f64, f64, f64)>,
    pub needs_accessibility: bool,
}

/// An update changes the app's signature, and macOS then refuses the permission given to the version before while
/// System Settings still shows it as on: forgets that entry, so that this version is listed anew.
fn forget_permission() {
    let _ = std::process::Command::new("/usr/bin/tccutil").args(["reset", "Accessibility", BUNDLE_ID]).output();
}

/// The first start of another version than `seen`: an entry that no longer counts is forgotten, so that allowing the
/// app again in System Settings works without removing it there first.
pub fn after_update(seen: &str) -> bool {
    let new = seen != env!("CARGO_PKG_VERSION");
    // SAFETY: AXIsProcessTrusted takes no pointers and is thread-safe.
    if new && !unsafe { AXIsProcessTrusted() } {
        forget_permission();
    }
    new
}

/// Shows macOS's own Accessibility request, whose button opens the settings page with this app in the list.
pub fn prompt_accessibility() -> bool {
    forget_permission();
    // SAFETY: `kAXTrustedCheckOptionPrompt`, `kCFBooleanTrue`, and `kCFTypeDictionary*CallBacks` are
    // static CoreFoundation/ApplicationServices symbols; keys/values have length 1.
    unsafe {
        let keys = [kAXTrustedCheckOptionPrompt];
        let vals = [kCFBooleanTrue];
        let dict = Cf(CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            vals.as_ptr(),
            1,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        ));
        AXIsProcessTrustedWithOptions(dict.0)
    }
}

/// Captures the active selection text and screen bounds. Safe to call off the main thread.
pub fn capture(primary_screen_height: f64) -> Capture {
    // SAFETY: AXIsProcessTrusted takes no pointers and is thread-safe.
    if !unsafe { AXIsProcessTrusted() } {
        return Capture { text: String::new(), rect: None, needs_accessibility: true };
    }

    let (ax_text, ax_rect) = read_ax(primary_screen_height);
    let text = match ax_text.filter(|t| !t.trim().is_empty()) {
        // some apps give only a part of a long selection (VS Code and other Monaco editors: its first and last 500
        // characters): copy it too and keep the longer text
        Some(t) if t.chars().count() >= LONG_SELECTION => {
            copy_selection(Duration::from_millis(1500)).filter(|c| c.len() > t.len()).unwrap_or(t)
        }
        Some(t) => t,
        None => copy_selection(Duration::from_millis(300)).unwrap_or_default(),
    };
    Capture { text: text.trim().to_string(), rect: ax_rect, needs_accessibility: false }
}

fn read_ax(primary_screen_height: f64) -> (Option<String>, Option<(f64, f64, f64, f64)>) {
    // SAFETY: AXUIElementCreateSystemWide returns an owned AXUIElementRef.
    let sys = Cf(unsafe { AXUIElementCreateSystemWide() });
    if sys.0.is_null() {
        return (None, None);
    }

    let attr_focused = cf_str(c"AXFocusedUIElement");
    let mut focused_ptr: *const c_void = std::ptr::null();
    // SAFETY: `sys.0` and `attr_focused.0` are valid CF objects; `focused_ptr` receives a retained ref on 0.
    let err = unsafe { AXUIElementCopyAttributeValue(sys.0, attr_focused.0, &mut focused_ptr) };
    let focused = Cf(focused_ptr);
    if err != 0 || focused.0.is_null() {
        return (None, None);
    }

    let attr_sel = cf_str(c"AXSelectedText");
    let mut sel_ptr: *const c_void = std::ptr::null();
    // SAFETY: `focused.0` and `attr_sel.0` are valid CF objects.
    let sel_err = unsafe { AXUIElementCopyAttributeValue(focused.0, attr_sel.0, &mut sel_ptr) };
    let sel = Cf(sel_ptr);
    let text = if sel_err == 0 { read_cf_string(sel.0) } else { None };

    let attr_range = cf_str(c"AXSelectedTextRange");
    let mut range_ptr: *const c_void = std::ptr::null();
    // SAFETY: `focused.0` and `attr_range.0` are valid CF objects.
    let range_err = unsafe { AXUIElementCopyAttributeValue(focused.0, attr_range.0, &mut range_ptr) };
    let range = Cf(range_ptr);
    let mut rect = None;
    if range_err == 0 && !range.0.is_null() {
        let attr_bounds = cf_str(c"AXBoundsForRange");
        let mut bounds_ptr: *const c_void = std::ptr::null();
        // SAFETY: `focused.0`, `attr_bounds.0`, and `range.0` are valid CF objects.
        let b_err =
            unsafe { AXUIElementCopyParameterizedAttributeValue(focused.0, attr_bounds.0, range.0, &mut bounds_ptr) };
        let bounds = Cf(bounds_ptr);
        if b_err == 0 && !bounds.0.is_null() {
            let mut cg = CGRect::default();
            // SAFETY: `bounds.0` is a valid AXValueRef; `cg` matches `kAXValueCGRectType`.
            if unsafe { AXValueGetValue(bounds.0, K_AX_VALUE_CGRECT_TYPE, (&mut cg as *mut CGRect).cast()) }
                && (cg.size.width > 0.0 || cg.size.height > 0.0)
            {
                let ns_y = primary_screen_height - cg.origin.y - cg.size.height;
                rect = Some((cg.origin.x, ns_y, cg.size.width, cg.size.height));
            }
        }
    }
    (text, rect)
}

type PasteboardSnapshot = Vec<Vec<(Retained<NSPasteboardType>, Retained<NSData>)>>;

fn snapshot_pasteboard(pb: &NSPasteboard) -> PasteboardSnapshot {
    let Some(items) = pb.pasteboardItems() else {
        return vec![];
    };
    let mut out = Vec::with_capacity(items.len());
    for i in 0..items.len() {
        let item = items.objectAtIndex(i);
        let types = item.types();
        let mut entries = Vec::with_capacity(types.len());
        for j in 0..types.len() {
            let t = types.objectAtIndex(j);
            if let Some(data) = item.dataForType(&t) {
                entries.push((t, data));
            }
        }
        if !entries.is_empty() {
            out.push(entries);
        }
    }
    out
}

fn restore_pasteboard(pb: &NSPasteboard, snapshot: PasteboardSnapshot) {
    pb.clearContents();
    if snapshot.is_empty() {
        return;
    }
    let mut objs: Vec<Retained<ProtocolObject<dyn NSPasteboardWriting>>> = Vec::with_capacity(snapshot.len());
    for entries in snapshot {
        let item = NSPasteboardItem::new();
        for (t, data) in entries {
            item.setData_forType(&data, &t);
        }
        objs.push(ProtocolObject::from_retained(item));
    }
    let arr = NSArray::from_retained_slice(&objs);
    pb.writeObjects(&arr);
}

/// The selection by `⌘C`, waiting up to `wait` for the app; the clipboard gets its content back.
fn copy_selection(wait: Duration) -> Option<String> {
    // SAFETY: NSPasteboardTypeString is a static AppKit constant; NSPasteboard generalPasteboard is thread-safe for reading/writing.
    let string_type = unsafe { NSPasteboardTypeString };
    let pb = NSPasteboard::generalPasteboard();
    let before = pb.changeCount();
    let snapshot = snapshot_pasteboard(&pb);

    // SAFETY: CGEventSource/CGEvent calls use valid constants and are released via Cf guard.
    unsafe {
        let src = Cf(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE));
        let down = Cf(CGEventCreateKeyboardEvent(src.0, K_VK_ANSI_C, true));
        let up = Cf(CGEventCreateKeyboardEvent(src.0, K_VK_ANSI_C, false));
        if !down.0.is_null() && !up.0.is_null() {
            CGEventSetFlags(down.0, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventSetFlags(up.0, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, down.0);
            CGEventPost(K_CG_HID_EVENT_TAP, up.0);
        }
    }

    let t0 = Instant::now();
    let mut copied = None;
    let mut changed: Option<Instant> = None;
    while t0.elapsed() < wait {
        if pb.changeCount() != before {
            copied = pb.stringForType(string_type).map(|s| s.to_string()).filter(|s| !s.is_empty());
            // an app may clear the pasteboard first and write the text a moment later
            if copied.is_some() || changed.get_or_insert_with(Instant::now).elapsed() > Duration::from_millis(60) {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    if pb.changeCount() != before {
        restore_pasteboard(&pb, snapshot);
    }
    copied
}
