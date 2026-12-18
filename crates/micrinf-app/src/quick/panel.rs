//! Non-activating floating NSPanel with vibrancy and a transparent WKWebView, positioned beside the selection.
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{define_class, msg_send, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSBackingStoreType, NSColor, NSEvent, NSEventMask, NSFloatingWindowLevel, NSPanel, NSScreen, NSView,
    NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView,
    NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use raw_window_handle::{AppKitWindowHandle, HandleError, HasWindowHandle, RawWindowHandle, WindowHandle};
use serde_json::Value;
use wry::WebViewBuilder;

use super::place::{clamp_frame, frame_beside, visible_at, Rect, Screen, EDGE_MARGIN};

const INITIAL_HEIGHT: f64 = 120.0;
const KEY_ESCAPE: u16 = 53;

define_class!(
    // SAFETY: NSPanel subclass only overrides key/main window eligibility and has no Drop.
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    #[name = "MicrinfQuickPanel"]
    struct QuickPanel;

    impl QuickPanel {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            true
        }

        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            false
        }
    }
);

impl QuickPanel {
    fn new(mtm: MainThreadMarker, rect: NSRect) -> Retained<Self> {
        let mask = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
        let alloc = Self::alloc(mtm).set_ivars(());
        // SAFETY: NSPanel's designated initializer `initWithContentRect:styleMask:backing:defer:`.
        unsafe {
            msg_send![
                super(alloc),
                initWithContentRect: rect,
                styleMask: mask,
                backing: NSBackingStoreType::Buffered,
                defer: false
            ]
        }
    }
}

struct ViewHandle(NonNull<c_void>);

impl HasWindowHandle for ViewHandle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let raw = RawWindowHandle::AppKit(AppKitWindowHandle::new(self.0));
        // SAFETY: `self.0` is a valid NSVisualEffectView pointer that outlives this borrow during build_as_child.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }
}

/// One step of the user dragging a panel.
#[derive(Clone, Copy, Debug)]
pub enum Drag {
    Start,
    To(f64, f64),
}

pub struct Panel {
    width: f64,
    max_height: f64,
    panel: Retained<QuickPanel>,
    webview: wry::WebView,
    visible: bool,
    /// a click outside the app closes the panel (the quick panel); else only Esc and the close button do
    click_away_closes: bool,
    on_dismiss: Rc<dyn Fn()>,
    /// event monitors of the open panel (`watch`), removed when it closes
    monitors: Vec<Retained<AnyObject>>,
    /// the panel's left and top edges when the running drag began
    drag_from: Option<(f64, f64)>,
}

impl Panel {
    /// A panel of `width` points showing `html` (the quick panel's, or the capture panel's); at most `max_height` high.
    pub fn new(
        mtm: MainThreadMarker,
        html: &str,
        width: f64,
        max_height: f64,
        on_ipc: impl Fn(&str) + 'static,
        on_dismiss: impl Fn() + 'static,
    ) -> Self {
        let init_rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(width, INITIAL_HEIGHT));
        let panel = QuickPanel::new(mtm, init_rect);
        panel.setFloatingPanel(true);
        panel.setLevel(NSFloatingWindowLevel);
        panel.setHidesOnDeactivate(false);
        panel.setOpaque(false);
        panel.setBackgroundColor(Some(&NSColor::clearColor()));
        panel.setHasShadow(true);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces | NSWindowCollectionBehavior::FullScreenAuxiliary,
        );

        let effect = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), init_rect);
        effect.setMaterial(NSVisualEffectMaterial::Popover);
        effect.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        effect.setState(NSVisualEffectState::Active);
        effect.setWantsLayer(true);
        // SAFETY: `effect` has a backing CALayer after `setWantsLayer(true)`.
        unsafe {
            let layer: Option<Retained<AnyObject>> = msg_send![&*effect, layer];
            if let Some(layer) = layer {
                let _: () = msg_send![&*layer, setCornerRadius: 14.0f64];
                let _: () = msg_send![&*layer, setMasksToBounds: true];
            }
        }
        let view_ref: &NSView = &effect;
        panel.setContentView(Some(view_ref));

        let view_ptr = NonNull::from(view_ref).cast::<c_void>();
        let webview = WebViewBuilder::new()
            .with_transparent(true)
            .with_html(html)
            .with_ipc_handler(move |req: wry::http::Request<String>| on_ipc(req.body()))
            .with_accept_first_mouse(true)
            .build_as_child(&ViewHandle(view_ptr))
            .expect("creating quick panel webview");

        Self {
            width,
            max_height,
            panel,
            webview,
            visible: false,
            click_away_closes: true,
            on_dismiss: Rc::new(on_dismiss),
            monitors: vec![],
            drag_from: None,
        }
    }

    /// Watches clicks outside the app and the Escape key; only while the panel is open.
    fn watch(&mut self) {
        let dismiss = self.on_dismiss.clone();
        let mouse = RcBlock::new(move |_ev: NonNull<NSEvent>| dismiss());
        let clicks = self.click_away_closes.then(|| {
            NSEvent::addGlobalMonitorForEventsMatchingMask_handler(
                NSEventMask::LeftMouseDown | NSEventMask::RightMouseDown | NSEventMask::OtherMouseDown,
                &mouse,
            )
        });

        let dismiss = self.on_dismiss.clone();
        let key = RcBlock::new(move |ev: NonNull<NSEvent>| {
            // SAFETY: `ev` is a valid NSEvent pointer provided by AppKit's global monitor.
            if unsafe { ev.as_ref() }.keyCode() == KEY_ESCAPE {
                dismiss();
            }
        });
        let keys = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &key);

        let dismiss = self.on_dismiss.clone();
        let own = &*self.panel as *const QuickPanel as usize;
        let local = RcBlock::new(move |ev: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: `ev` is a valid NSEvent pointer provided by AppKit's local monitor.
            let ev_ref = unsafe { ev.as_ref() };
            // only the panel's own keys: Esc in another window of the app (the save dialog) is that window's
            let in_panel = ev_ref
                .window(MainThreadMarker::new().expect("monitors run on the main thread"))
                .is_some_and(|w| std::ptr::eq(Retained::as_ptr(&w).cast::<u8>(), own as *const u8));
            if in_panel && ev_ref.keyCode() == KEY_ESCAPE {
                dismiss();
                return std::ptr::null_mut();
            }
            ev.as_ptr()
        });
        // SAFETY: `local` returns either null or the original `NSEvent` pointer.
        let own_keys = unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &local) };

        self.monitors = [clicks.flatten(), keys, own_keys].into_iter().flatten().collect();
    }

    /// Clicks outside the app leave the panel open (a capture is not lost by a stray click).
    pub fn keep_on_click_away(mut self) -> Self {
        self.click_away_closes = false;
        self
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    fn sync_webview_bounds(&self, height: f64) {
        let _ = self.webview.set_bounds(wry::Rect {
            position: wry::dpi::LogicalPosition::new(0.0, 0.0).into(),
            size: wry::dpi::LogicalSize::new(self.width, height).into(),
        });
    }

    pub fn show(&mut self, mtm: MainThreadMarker, anchor: Option<(f64, f64, f64, f64)>) {
        let frame = compute_frame(mtm, anchor, self.width, INITIAL_HEIGHT);
        self.panel.setFrame_display(frame, true);
        self.sync_webview_bounds(INITIAL_HEIGHT);
        self.panel.orderFrontRegardless();
        // the keyboard goes to the request field at once; the app in front stays active and gets it back on closing
        self.panel.makeKeyWindow();
        let _ = self.webview.focus();
        if !self.visible {
            self.visible = true;
            self.watch();
        }
    }

    pub fn resize(&self, mtm: MainThreadMarker, height: f64) {
        if !self.is_visible() {
            return;
        }
        let cur = self.panel.frame();
        let visible = visible_at(&screens(mtm), cur.origin.x + cur.size.width / 2.0, cur.origin.y);
        let max_h = (visible.h - EDGE_MARGIN * 2.0).clamp(120.0, self.max_height);
        let h = height.clamp(84.0, max_h);
        let top = cur.origin.y + cur.size.height;
        let y = (top - h).min(visible.y + visible.h - h - EDGE_MARGIN).max(visible.y + EDGE_MARGIN);
        let next = NSRect::new(NSPoint::new(cur.origin.x, y), NSSize::new(self.width, h));
        self.panel.setFrame_display(next, true);
        self.sync_webview_bounds(h);
    }

    /// The page drags the panel by its top strip: `Start` when the button goes down, then `To` with how far the pointer
    /// moved since (in points, y down as the page counts). Kept on a screen; only the open panel moves, the next opening goes beside its anchor again.
    pub fn drag(&mut self, mtm: MainThreadMarker, step: Drag) {
        if !self.is_visible() {
            return;
        }
        let cur = self.panel.frame();
        match step {
            Drag::Start => self.drag_from = Some((cur.origin.x, cur.origin.y + cur.size.height)),
            Drag::To(dx, dy) => {
                let Some((x, top)) = self.drag_from else { return };
                let f = clamp_frame(&screens(mtm), x + dx, top - dy, cur.size.width, cur.size.height);
                self.panel.setFrameOrigin(NSPoint::new(f.x, f.y));
            }
        }
    }

    pub fn hide(&mut self) {
        if self.visible {
            self.visible = false;
            for m in self.monitors.drain(..) {
                // SAFETY: `m` was returned by one of NSEvent's add...Monitor methods and is removed once.
                unsafe { NSEvent::removeMonitor(&m) };
            }
            self.panel.orderOut(None);
        }
    }

    pub fn eval(&self, events: &[Value]) {
        if events.is_empty() {
            return;
        }
        let _ = self.webview.evaluate_script(&format!("window.quickPanel({})", Value::Array(events.to_vec())));
    }
}

pub fn primary_screen_height(mtm: MainThreadMarker) -> f64 {
    let screens = NSScreen::screens(mtm);
    if screens.is_empty() {
        return 900.0;
    }
    screens.objectAtIndex(0).frame().size.height
}

fn rect_of(r: NSRect) -> Rect {
    Rect::new(r.origin.x, r.origin.y, r.size.width, r.size.height)
}

/// The displays now (frame and usable area of each).
pub fn screens(mtm: MainThreadMarker) -> Vec<Screen> {
    let list = NSScreen::screens(mtm);
    (0..list.len())
        .map(|i| {
            let s = list.objectAtIndex(i);
            Screen { frame: rect_of(s.frame()), visible: rect_of(s.visibleFrame()) }
        })
        .collect()
}

fn compute_frame(mtm: MainThreadMarker, anchor: Option<(f64, f64, f64, f64)>, width: f64, height: f64) -> NSRect {
    let mouse = NSEvent::mouseLocation();
    let (ax, ay, aw, ah) = anchor.unwrap_or((mouse.x, mouse.y - 10.0, 1.0, 20.0));
    let f = frame_beside(Rect::new(ax, ay, aw, ah), &screens(mtm), width, height);
    NSRect::new(NSPoint::new(f.x, f.y), NSSize::new(f.w, f.h))
}
