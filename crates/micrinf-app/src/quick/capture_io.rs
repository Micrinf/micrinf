//! The capture panel's two actions on the picture, both with the original PNG as the screen gave it (not the scaled
//! copy that the model reads): copying it to the clipboard, and saving it through the system's save dialog.
use std::path::PathBuf;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::MainThreadMarker;
use objc2_app_kit::{
    NSApplication, NSModalResponse, NSModalResponseOK, NSPasteboard, NSPasteboardItem, NSPasteboardTypePNG,
    NSPasteboardWriting, NSSavePanel,
};
use objc2_foundation::{NSArray, NSData, NSString, NSURL};

/// Puts the PNG on the clipboard (as a picture: pasting into a chat, a mail or Preview gives the picture).
pub fn copy_png(png: &[u8]) -> bool {
    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let item = NSPasteboardItem::new();
    let data = NSData::with_bytes(png);
    // SAFETY: NSPasteboardTypePNG is a static AppKit constant.
    let ok = item.setData_forType(&data, unsafe { NSPasteboardTypePNG });
    let objects: Retained<NSArray<ProtocolObject<dyn NSPasteboardWriting>>> =
        NSArray::from_retained_slice(&[ProtocolObject::from_retained(item)]);
    ok && pb.writeObjects(&objects)
}

/// What the save dialog came to.
pub enum Saved {
    /// the file written
    Done(PathBuf),
    Cancelled,
    Failed(String),
}

/// The system's save dialog for `png`, starting in `dir` with `name` offered. `done` is called on the main thread
/// when the dialog closes (it does not block the app's event loop meanwhile).
pub fn save_png(
    mtm: MainThreadMarker,
    png: std::sync::Arc<Vec<u8>>,
    name: &str,
    dir: &std::path::Path,
    done: impl Fn(Saved) + 'static,
) {
    // the app is in the background (the panel does not activate it): the dialog needs it in front to take the keys
    #[allow(deprecated)]
    NSApplication::sharedApplication(mtm).activateIgnoringOtherApps(true);
    let panel = NSSavePanel::savePanel(mtm);
    panel.setNameFieldStringValue(&NSString::from_str(name));
    panel.setCanCreateDirectories(true);
    // the dialog adds `.png` to a name typed without it, and asks about an existing file of that name itself
    #[allow(deprecated)]
    panel.setAllowedFileTypes(Some(&NSArray::from_retained_slice(&[NSString::from_str("png")])));
    panel.setExtensionHidden(false);
    panel.setDirectoryURL(Some(&NSURL::fileURLWithPath(&NSString::from_str(&dir.to_string_lossy()))));
    let shown = panel.clone();
    let handler = RcBlock::new(move |response: NSModalResponse| {
        if response != NSModalResponseOK {
            return done(Saved::Cancelled);
        }
        let path = shown.URL().and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string()));
        match path {
            Some(p) => match super::capture::write_png(&p, &png) {
                Ok(written) => done(Saved::Done(written)),
                Err(e) => done(Saved::Failed(e.to_string())),
            },
            None => done(Saved::Failed("no file was chosen".into())),
        }
    });
    panel.beginWithCompletionHandler(&handler);
}
