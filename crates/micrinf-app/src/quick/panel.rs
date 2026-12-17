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

const QUICK_HTML: &str = include_str!("../ui/quick.html");
const PANEL_WIDTH: f64 = 356.0;
const INITIAL_HEIGHT: f64 = 120.0;
const MAX_HEIGHT: f64 = 520.0;
const EDGE_MARGIN: f64 = 10.0;
const ANCHOR_GAP: f64 = 12.0;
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

pub struct Panel {
    panel: Retained<QuickPanel>,
    webview: wry::WebView,
    visible: bool,
    on_dismiss: Rc<dyn Fn()>,
    /// event monitors of the open panel (`watch`), removed when it closes
    monitors: Vec<Retained<AnyObject>>,
}

impl Panel {
    pub fn new(mtm: MainThreadMarker, on_ipc: impl Fn(&str) + 'static, on_dismiss: impl Fn() + 'static) -> Self {
        let init_rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(PANEL_WIDTH, INITIAL_HEIGHT));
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
            .with_html(QUICK_HTML)
            .with_ipc_handler(move |req: wry::http::Request<String>| on_ipc(req.body()))
            .with_accept_first_mouse(true)
            .build_as_child(&ViewHandle(view_ptr))
            .expect("creating quick panel webview");

        Self { panel, webview, visible: false, on_dismiss: Rc::new(on_dismiss), monitors: vec![] }
    }

    /// Watches clicks outside the app and the Escape key; only while the panel is open.
    fn watch(&mut self) {
        let dismiss = self.on_dismiss.clone();
        let mouse = RcBlock::new(move |_ev: NonNull<NSEvent>| dismiss());
        let clicks = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(
            NSEventMask::LeftMouseDown | NSEventMask::RightMouseDown | NSEventMask::OtherMouseDown,
            &mouse,
        );

        let dismiss = self.on_dismiss.clone();
        let key = RcBlock::new(move |ev: NonNull<NSEvent>| {
            // SAFETY: `ev` is a valid NSEvent pointer provided by AppKit's global monitor.
            if unsafe { ev.as_ref() }.keyCode() == KEY_ESCAPE {
                dismiss();
            }
        });
        let keys = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &key);

        let dismiss = self.on_dismiss.clone();
        let local = RcBlock::new(move |ev: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: `ev` is a valid NSEvent pointer provided by AppKit's local monitor.
            if unsafe { ev.as_ref() }.keyCode() == KEY_ESCAPE {
                dismiss();
                return std::ptr::null_mut();
            }
            ev.as_ptr()
        });
        // SAFETY: `local` returns either null or the original `NSEvent` pointer.
        let own_keys = unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(NSEventMask::KeyDown, &local) };

        self.monitors = [clicks, keys, own_keys].into_iter().flatten().collect();
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    fn sync_webview_bounds(&self, height: f64) {
        let _ = self.webview.set_bounds(wry::Rect {
            position: wry::dpi::LogicalPosition::new(0.0, 0.0).into(),
            size: wry::dpi::LogicalSize::new(PANEL_WIDTH, height).into(),
        });
    }

    pub fn show(&mut self, mtm: MainThreadMarker, anchor: Option<(f64, f64, f64, f64)>) {
        let frame = compute_frame(mtm, anchor, INITIAL_HEIGHT);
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
        let visible = screen_visible_for_point(mtm, NSPoint::new(cur.origin.x + cur.size.width / 2.0, cur.origin.y));
        let max_h = (visible.size.height - EDGE_MARGIN * 2.0).clamp(120.0, MAX_HEIGHT);
        let h = height.clamp(84.0, max_h);
        let top = cur.origin.y + cur.size.height;
        let y =
            (top - h).min(visible.origin.y + visible.size.height - h - EDGE_MARGIN).max(visible.origin.y + EDGE_MARGIN);
        let next = NSRect::new(NSPoint::new(cur.origin.x, y), NSSize::new(PANEL_WIDTH, h));
        self.panel.setFrame_display(next, true);
        self.sync_webview_bounds(h);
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

fn screen_visible_for_point(mtm: MainThreadMarker, pt: NSPoint) -> NSRect {
    let screens = NSScreen::screens(mtm);
    for i in 0..screens.len() {
        let s = screens.objectAtIndex(i);
        let f = s.frame();
        if pt.x >= f.origin.x
            && pt.x <= f.origin.x + f.size.width
            && pt.y >= f.origin.y
            && pt.y <= f.origin.y + f.size.height
        {
            return s.visibleFrame();
        }
    }
    if !screens.is_empty() {
        return screens.objectAtIndex(0).visibleFrame();
    }
    NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(1440.0, 900.0))
}

fn compute_frame(mtm: MainThreadMarker, anchor: Option<(f64, f64, f64, f64)>, height: f64) -> NSRect {
    let mouse = NSEvent::mouseLocation();
    let (ax, ay, aw, ah) = anchor.unwrap_or((mouse.x, mouse.y - 10.0, 1.0, 20.0));
    let center = NSPoint::new(ax + aw / 2.0, ay + ah / 2.0);
    let vis = screen_visible_for_point(mtm, center);

    let right_space = (vis.origin.x + vis.size.width) - (ax + aw + ANCHOR_GAP);
    let left_space = (ax - ANCHOR_GAP) - vis.origin.x;

    let raw_x = if right_space >= PANEL_WIDTH {
        ax + aw + ANCHOR_GAP
    } else if left_space >= PANEL_WIDTH {
        ax - ANCHOR_GAP - PANEL_WIDTH
    } else if right_space >= left_space {
        ax + aw + ANCHOR_GAP
    } else {
        ax - ANCHOR_GAP - PANEL_WIDTH
    };

    let min_x = vis.origin.x + EDGE_MARGIN;
    let max_x = (vis.origin.x + vis.size.width - PANEL_WIDTH - EDGE_MARGIN).max(min_x);
    let x = raw_x.clamp(min_x, max_x);

    let min_y = vis.origin.y + EDGE_MARGIN;
    let max_y = (vis.origin.y + vis.size.height - height - EDGE_MARGIN).max(min_y);
    // Align the panel's top edge with the top of the selection (AppKit y is bottom-left).
    let y = (ay + ah - height).clamp(min_y, max_y);

    NSRect::new(NSPoint::new(x, y), NSSize::new(PANEL_WIDTH, height))
}
