//! The macOS menus: the menu bar (WKWebView only gets Cmd+C / Cmd+V / Cmd+A / Cmd+Z when an Edit menu sends those
//! actions) and the status item in the menu bar's right side, which shows the server state with the Micrinf mark
//! (a template image: dimmed when stopped, a dot while loading or generating, a cross on error) and has a small menu.
//! Closing the window only hides it; Quit (Cmd+Q, or the status menu) goes through the app's quit logic.
use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, Sel};
use objc2::{define_class, msg_send, sel, AnyThread, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSColor, NSEventModifierFlags, NSForegroundColorAttributeName, NSImage, NSMenu, NSMenuItem,
    NSStatusBar, NSStatusItem, NSVariableStatusItemLength,
};
use objc2_foundation::{NSAttributedString, NSData, NSDictionary, NSSize, NSString};

/// What a menu item asks the app to do.
#[derive(Debug, Clone, Copy)]
pub enum Action {
    OpenChat,
    StartStop,
    Settings,
    Connect,
    Update,
    Quit,
    /// "Capture and Ask": the same as its global shortcut
    Capture,
    /// a command of the chat page ([`PAGE_COMMANDS`]): the page does it as for its own shortcut; `permissions` (the
    /// getting-started card) is not a menu item, the capture sends it when the permission is missing
    Page(&'static str),
}

/// The chat page's commands in the File and Chat menus, by the menu item's tag.
pub const PAGE_COMMANDS: &[&str] = &["new_chat", "history", "attach", "stop", "documents", "read_document"];

static HANDLER: OnceLock<Box<dyn Fn(Action) + Send + Sync>> = OnceLock::new();

fn fire(a: Action) {
    if let Some(h) = HANDLER.get() {
        h(a);
    }
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements; Target does not implement Drop
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "MicrinfMenuTarget"]
    struct Target;

    // SAFETY (the method attributes below): each method has the signature of an AppKit action, `- (void)name:(id)sender`
    // (`&self`, an optional object, no return value)
    impl Target {
        #[unsafe(method(openChat:))]
        fn open_chat(&self, _sender: Option<&AnyObject>) {
            fire(Action::OpenChat);
        }

        #[unsafe(method(startStop:))]
        fn start_stop(&self, _sender: Option<&AnyObject>) {
            fire(Action::StartStop);
        }

        #[unsafe(method(openSettings:))]
        fn open_settings(&self, _sender: Option<&AnyObject>) {
            fire(Action::Settings);
        }

        #[unsafe(method(openConnect:))]
        fn open_connect(&self, _sender: Option<&AnyObject>) {
            fire(Action::Connect);
        }

        #[unsafe(method(openUpdate:))]
        fn open_update(&self, _sender: Option<&AnyObject>) {
            fire(Action::Update);
        }

        #[unsafe(method(captureAsk:))]
        fn capture_ask(&self, _sender: Option<&AnyObject>) {
            fire(Action::Capture);
        }

        #[unsafe(method(pageCommand:))]
        fn page_command(&self, sender: Option<&AnyObject>) {
            let Some(sender) = sender else { return };
            // SAFETY: only NSMenuItems send this action, and `tag` is an NSMenuItem method returning NSInteger
            let tag: isize = unsafe { msg_send![sender, tag] };
            if let Some(c) = usize::try_from(tag).ok().and_then(|i| PAGE_COMMANDS.get(i)) {
                fire(Action::Page(c));
            }
        }

        #[unsafe(method(quitApp:))]
        fn quit_app(&self, _sender: Option<&AnyObject>) {
            fire(Action::Quit);
        }
    }
);

impl Target {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: NSObject's init
        unsafe { msg_send![super(this), init] }
    }
}

fn item(
    mtm: MainThreadMarker,
    title: &str,
    action: Option<Sel>,
    key: &str,
    mods: NSEventModifierFlags,
) -> Retained<NSMenuItem> {
    // SAFETY: every selector passed here is a standard AppKit responder action or one of Target's methods
    let it = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &NSString::from_str(title),
            action,
            &NSString::from_str(key),
        )
    };
    it.setKeyEquivalentModifierMask(mods);
    it
}

fn targeted(
    mtm: MainThreadMarker,
    target: &Target,
    title: &str,
    action: Sel,
    key: &str,
    mods: NSEventModifierFlags,
) -> Retained<NSMenuItem> {
    let it = item(mtm, title, Some(action), key, mods);
    // SAFETY: the target lives as long as the menus (kept in `Menus`)
    unsafe { it.setTarget(Some(target)) };
    it
}

fn submenu(mtm: MainThreadMarker, bar: &NSMenu, title: &str, items: Vec<Retained<NSMenuItem>>) -> Retained<NSMenu> {
    let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str(title));
    for i in &items {
        menu.addItem(i);
    }
    let top = NSMenuItem::new(mtm);
    top.setSubmenu(Some(&menu));
    bar.addItem(&top);
    menu
}

fn template(png: &[u8]) -> Option<Retained<NSImage>> {
    let img = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(png))?;
    img.setSize(NSSize { width: 18.0, height: 18.0 });
    img.setTemplate(true);
    Some(img)
}

/// The state shown by the status item.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Status {
    /// stopped | loading | ready | busy | error
    pub kind: String,
    /// first menu line (state, model) and second (context, memory, last reply speed)
    pub line1: String,
    pub line2: String,
    /// the app is attached to a server (the menu offers Stop instead of Start)
    pub connected: bool,
    /// "Micrinf v0.2.6 is available…" (empty: no newer release, the item is hidden)
    pub update: String,
}

/// The menus; keep it alive on the main thread.
pub struct Menus {
    _target: Retained<Target>,
    status_item: Retained<NSStatusItem>,
    line1: Retained<NSMenuItem>,
    line2: Retained<NSMenuItem>,
    start_stop: Retained<NSMenuItem>,
    update: Retained<NSMenuItem>,
    images: [Option<Retained<NSImage>>; 3],
    shown: Status,
}

pub fn install(handler: impl Fn(Action) + Send + Sync + 'static) -> Option<Menus> {
    let mtm = MainThreadMarker::new()?;
    let _ = HANDLER.set(Box::new(handler));
    let target = Target::new(mtm);
    let cmd = NSEventModifierFlags::Command;
    let cmd_shift = NSEventModifierFlags::Command | NSEventModifierFlags::Shift;
    let cmd_opt = NSEventModifierFlags::Command | NSEventModifierFlags::Option;
    let none = NSEventModifierFlags::empty();
    let sep = || NSMenuItem::separatorItem(mtm);
    let bar = NSMenu::new(mtm);
    submenu(
        mtm,
        &bar,
        "Micrinf",
        vec![
            targeted(mtm, &target, "Settings…", sel!(openSettings:), ",", cmd),
            sep(),
            item(mtm, "Hide Micrinf", Some(sel!(hide:)), "h", cmd),
            item(mtm, "Hide Others", Some(sel!(hideOtherApplications:)), "h", cmd_opt),
            item(mtm, "Show All", Some(sel!(unhideAllApplications:)), "", none),
            sep(),
            targeted(mtm, &target, "Quit Micrinf", sel!(quitApp:), "q", cmd),
        ],
    );
    // a page command: its tag is its index in PAGE_COMMANDS
    let page = |title: &str, cmd: &str, key: &str, mods: NSEventModifierFlags| {
        let it = targeted(mtm, &target, title, sel!(pageCommand:), key, mods);
        it.setTag(PAGE_COMMANDS.iter().position(|c| *c == cmd).expect("a page command") as isize);
        it
    };
    submenu(
        mtm,
        &bar,
        "File",
        vec![
            page("New Chat", "new_chat", "n", cmd),
            page("Show History", "history", "y", cmd),
            sep(),
            page("Attach Images…", "attach", "o", cmd),
            page("Add Document…", "read_document", "o", cmd_shift),
            sep(),
            item(mtm, "Close", Some(sel!(performClose:)), "w", cmd),
        ],
    );
    submenu(
        mtm,
        &bar,
        "Edit",
        vec![
            item(mtm, "Undo", Some(sel!(undo:)), "z", cmd),
            item(mtm, "Redo", Some(sel!(redo:)), "z", cmd_shift),
            sep(),
            item(mtm, "Cut", Some(sel!(cut:)), "x", cmd),
            item(mtm, "Copy", Some(sel!(copy:)), "c", cmd),
            item(mtm, "Paste", Some(sel!(paste:)), "v", cmd),
            item(mtm, "Select All", Some(sel!(selectAll:)), "a", cmd),
        ],
    );
    submenu(mtm, &bar, "View", vec![page("Documents", "documents", "d", cmd)]);
    submenu(
        mtm,
        &bar,
        "Chat",
        vec![
            page("Stop Reply", "stop", ".", cmd),
            sep(),
            targeted(mtm, &target, "Capture and Ask", sel!(captureAsk:), "", none),
        ],
    );
    let window = submenu(
        mtm,
        &bar,
        "Window",
        vec![
            item(mtm, "Minimize", Some(sel!(performMiniaturize:)), "m", cmd),
            item(mtm, "Zoom", Some(sel!(performZoom:)), "", none),
            NSMenuItem::separatorItem(mtm),
            targeted(mtm, &target, "Chat Window", sel!(openChat:), "0", cmd),
        ],
    );
    let app = NSApplication::sharedApplication(mtm);
    app.setMainMenu(Some(&bar));
    app.setWindowsMenu(Some(&window));

    // the status item
    let status_item = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
    let line1 = item(mtm, "Micrinf", None, "", none);
    let line2 = item(mtm, "", None, "", none);
    // the state line stays enabled (it has no action) so its colour is not dimmed; the detail line is plain grey
    line2.setEnabled(false);
    let start_stop = targeted(mtm, &target, "Start Server", sel!(startStop:), "", none);
    let update = targeted(mtm, &target, "", sel!(openUpdate:), "", none);
    update.setHidden(true);
    let menu = NSMenu::new(mtm);
    menu.setAutoenablesItems(false);
    for i in [
        line1.clone(),
        line2.clone(),
        update.clone(),
        NSMenuItem::separatorItem(mtm),
        targeted(mtm, &target, "Open Chat Window", sel!(openChat:), "", none),
        start_stop.clone(),
        targeted(mtm, &target, "Settings…", sel!(openSettings:), "", none),
        targeted(mtm, &target, "Connect Other Apps…", sel!(openConnect:), "", none),
        NSMenuItem::separatorItem(mtm),
        targeted(mtm, &target, "Quit Micrinf", sel!(quitApp:), "", none),
    ] {
        menu.addItem(&i);
    }
    status_item.setMenu(Some(&menu));
    let images = [
        template(include_bytes!("ui/menubar.png")),
        template(include_bytes!("ui/menubar-dot.png")),
        template(include_bytes!("ui/menubar-error.png")),
    ];
    let mut m = Menus {
        _target: target,
        status_item,
        line1,
        line2,
        start_stop,
        update,
        images,
        shown: Status { kind: "-".into(), ..Default::default() },
    };
    m.update(&Status {
        kind: "stopped".into(),
        line1: "Micrinf · looking for the server…".into(),
        ..Default::default()
    });
    Some(m)
}

impl Menus {
    pub fn update(&mut self, s: &Status) {
        if *s == self.shown {
            return;
        }
        let Some(mtm) = MainThreadMarker::new() else { return };
        if let Some(b) = self.status_item.button(mtm) {
            let img = match s.kind.as_str() {
                "loading" | "busy" => &self.images[1],
                "error" => &self.images[2],
                _ => &self.images[0],
            };
            b.setImage(img.as_deref());
            b.setAppearsDisabled(s.kind == "stopped");
            let tip = if s.line2.is_empty() { s.line1.clone() } else { format!("{}\n{}", s.line1, s.line2) };
            b.setToolTip(Some(&NSString::from_str(&tip)));
        }
        self.line1.setAttributedTitle(Some(&state_title(&s.kind, &s.line1)));
        self.line2.setTitle(&NSString::from_str(&s.line2));
        self.line2.setHidden(s.line2.is_empty());
        self.start_stop.setTitle(&NSString::from_str(if s.connected { "Stop Server" } else { "Start Server" }));
        self.update.setTitle(&NSString::from_str(&s.update));
        self.update.setHidden(s.update.is_empty());
        self.shown = s.clone();
    }
}

/// The state line (it already starts with its own symbol) in the state's colour: green when ready, blue while generating, orange while loading, red on error,
/// grey when stopped.
fn state_title(kind: &str, line: &str) -> Retained<NSAttributedString> {
    let color = match kind {
        "ready" => NSColor::systemGreenColor(),
        "busy" => NSColor::systemBlueColor(),
        "loading" => NSColor::systemOrangeColor(),
        "error" => NSColor::systemRedColor(),
        _ => NSColor::secondaryLabelColor(),
    };
    // SAFETY: NSForegroundColorAttributeName is an immutable AppKit constant
    let key = unsafe { NSForegroundColorAttributeName };
    let value: Retained<AnyObject> = color.into();
    let attrs = NSDictionary::from_retained_objects(&[key], &[value]);
    let text = NSString::from_str(line);
    // SAFETY: the attributes are a valid foreground-colour dictionary
    unsafe { NSAttributedString::initWithString_attributes(NSAttributedString::alloc(), &text, Some(&attrs)) }
}

/// The app's appearance: "light" or "dark" for every window (the pages follow through `prefers-color-scheme`), anything
/// else the system's. Main thread only; elsewhere it does nothing.
pub fn set_appearance(theme: &str) {
    use objc2_app_kit::{NSAppearance, NSAppearanceNameAqua, NSAppearanceNameDarkAqua};
    let Some(mtm) = MainThreadMarker::new() else { return };
    // SAFETY: the two names are AppKit's own constants, valid for the life of the process
    let name = unsafe {
        match theme {
            "light" => Some(NSAppearanceNameAqua),
            "dark" => Some(NSAppearanceNameDarkAqua),
            _ => None,
        }
    };
    let appearance = name.and_then(NSAppearance::appearanceNamed);
    NSApplication::sharedApplication(mtm).setAppearance(appearance.as_deref());
}
