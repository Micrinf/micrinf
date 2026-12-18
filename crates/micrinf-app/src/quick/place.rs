//! Where a floating panel goes: beside an anchor on the screen the anchor is on, inside that screen's usable area.
//! Pure, in AppKit coordinates (origin bottom left), so that one and several displays can be tested.

/// A rectangle `x, y` (bottom left corner), `w`, `h`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Rect {
        Rect { x, y, w, h }
    }

    fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

/// A display: its whole frame, and the part the menu bar and the Dock leave.
#[derive(Clone, Copy, Debug)]
pub struct Screen {
    pub frame: Rect,
    pub visible: Rect,
}

/// Distance kept from the edges of the usable area, and from the anchor.
pub const EDGE_MARGIN: f64 = 10.0;
pub const ANCHOR_GAP: f64 = 12.0;

/// The usable area of the screen that holds `(x, y)`; the first screen when none does (a point just outside).
pub fn visible_at(screens: &[Screen], x: f64, y: f64) -> Rect {
    screens
        .iter()
        .find(|s| s.frame.contains(x, y))
        .or(screens.first())
        .map(|s| s.visible)
        .unwrap_or(Rect::new(0.0, 0.0, 1440.0, 900.0))
}

/// The frame of a panel of `width` x `height` beside `anchor` (the selection or the captured area): to the right of it
/// if that fits, else to the left, else on the side with more room; its top edge level with the anchor's top. Always
/// inside the usable area of the screen the anchor's centre is on (and smaller than it: the height is cut to fit).
pub fn frame_beside(anchor: Rect, screens: &[Screen], width: f64, height: f64) -> Rect {
    let vis = visible_at(screens, anchor.x + anchor.w / 2.0, anchor.y + anchor.h / 2.0);
    let width = width.min((vis.w - EDGE_MARGIN * 2.0).max(1.0));
    let height = height.min((vis.h - EDGE_MARGIN * 2.0).max(1.0));
    let right_space = (vis.x + vis.w) - (anchor.x + anchor.w + ANCHOR_GAP);
    let left_space = (anchor.x - ANCHOR_GAP) - vis.x;
    let raw_x = if right_space >= width {
        anchor.x + anchor.w + ANCHOR_GAP
    } else if left_space >= width {
        anchor.x - ANCHOR_GAP - width
    } else if right_space >= left_space {
        anchor.x + anchor.w + ANCHOR_GAP
    } else {
        anchor.x - ANCHOR_GAP - width
    };
    let min_x = vis.x + EDGE_MARGIN;
    let max_x = (vis.x + vis.w - width - EDGE_MARGIN).max(min_x);
    let x = raw_x.clamp(min_x, max_x);
    let min_y = vis.y + EDGE_MARGIN;
    let max_y = (vis.y + vis.h - height - EDGE_MARGIN).max(min_y);
    // AppKit's y grows upwards: the panel's top is `y + height`
    let y = (anchor.y + anchor.h - height).clamp(min_y, max_y);
    Rect::new(x, y, width, height)
}

/// A frame of `width` x `height` with its top-left corner at `(x, top)` (AppKit y up), moved by the user, kept inside the
/// usable area of the screen that holds its centre; the screen it was on may be gone (a display unplugged), then the first.
pub fn clamp_frame(screens: &[Screen], x: f64, top: f64, width: f64, height: f64) -> Rect {
    let vis = visible_at(screens, x + width / 2.0, top - height / 2.0);
    let width = width.min((vis.w - EDGE_MARGIN * 2.0).max(1.0));
    let height = height.min((vis.h - EDGE_MARGIN * 2.0).max(1.0));
    let min_x = vis.x + EDGE_MARGIN;
    let max_x = (vis.x + vis.w - width - EDGE_MARGIN).max(min_x);
    let min_y = vis.y + EDGE_MARGIN;
    let max_y = (vis.y + vis.h - height - EDGE_MARGIN).max(min_y);
    Rect::new(x.clamp(min_x, max_x), (top - height).clamp(min_y, max_y), width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAIN: Screen =
        Screen { frame: Rect::new(0.0, 0.0, 1440.0, 900.0), visible: Rect::new(0.0, 0.0, 1440.0, 875.0) };
    // a second display to the right, a little lower than the first
    const SIDE: Screen =
        Screen { frame: Rect::new(1440.0, -180.0, 1920.0, 1080.0), visible: Rect::new(1440.0, -180.0, 1920.0, 1055.0) };

    fn inside(f: Rect, v: Rect) -> bool {
        f.x >= v.x && f.y >= v.y && f.x + f.w <= v.x + v.w && f.y + f.h <= v.y + v.h
    }

    #[test]
    fn beside_the_anchor_on_one_display() {
        let a = Rect::new(300.0, 400.0, 200.0, 100.0);
        let f = frame_beside(a, &[MAIN], 356.0, 300.0);
        assert_eq!((f.x, f.w, f.h), (512.0, 356.0, 300.0));
        assert_eq!(f.y + f.h, 500.0, "its top level with the anchor's top");
        // no room on the right: the left
        let f = frame_beside(Rect::new(1200.0, 400.0, 200.0, 100.0), &[MAIN], 356.0, 300.0);
        assert_eq!(f.x, 1200.0 - 12.0 - 356.0);
        // never off the screen: an anchor at the top and at the bottom, and one in a corner
        for a in [Rect::new(10.0, 860.0, 20.0, 15.0), Rect::new(1420.0, 0.0, 20.0, 15.0), Rect::new(0.0, 0.0, 1.0, 1.0)]
        {
            assert!(inside(frame_beside(a, &[MAIN], 356.0, 520.0), MAIN.visible), "{a:?}");
        }
        // a panel taller than the screen is cut to it
        let f = frame_beside(a_center(), &[MAIN], 356.0, 2000.0);
        assert!(inside(f, MAIN.visible) && f.h < 2000.0);
    }

    fn a_center() -> Rect {
        Rect::new(700.0, 400.0, 50.0, 50.0)
    }

    #[test]
    fn on_the_screen_of_the_anchor_with_two_displays() {
        let both = [MAIN, SIDE];
        // an area on the second display: the panel is there, not on the first
        let a = Rect::new(2000.0, 300.0, 400.0, 300.0);
        let f = frame_beside(a, &both, 440.0, 600.0);
        assert!(inside(f, SIDE.visible) && f.x > 1440.0, "{f:?}");
        // at the right edge of the second display: to the left of the area, still on it
        let f = frame_beside(Rect::new(3200.0, 500.0, 150.0, 100.0), &both, 440.0, 600.0);
        assert!(inside(f, SIDE.visible) && f.x + f.w <= 3200.0, "{f:?}");
        // at the seam: the panel stays on the screen its centre is on, never across the border
        let f = frame_beside(Rect::new(1400.0, 500.0, 60.0, 60.0), &both, 440.0, 400.0);
        assert!(inside(f, MAIN.visible) || inside(f, SIDE.visible), "{f:?}");
        // the lower part of the second display, below the first one's bottom edge
        let f = frame_beside(Rect::new(1600.0, -150.0, 100.0, 80.0), &both, 440.0, 600.0);
        assert!(inside(f, SIDE.visible), "{f:?}");
        // a point outside every display falls back to the first
        assert_eq!(visible_at(&both, -500.0, 100.0), MAIN.visible);
    }

    #[test]
    fn a_moved_panel_stays_on_a_screen() {
        let both = [MAIN, SIDE];
        // inside: unchanged (top 600, height 300: bottom 300)
        let f = clamp_frame(&both, 100.0, 600.0, 356.0, 300.0);
        assert_eq!((f.x, f.y), (100.0, 300.0));
        // dragged off every edge: pulled back
        for (x, top) in [(-500.0, 600.0), (5000.0, 600.0), (100.0, 5000.0), (100.0, -900.0)] {
            let f = clamp_frame(&both, x, top, 356.0, 300.0);
            assert!(inside(f, MAIN.visible) || inside(f, SIDE.visible), "{f:?}");
        }
        // on the second display it stays there; when that display is gone it comes back to the first
        assert!(clamp_frame(&both, 2000.0, 500.0, 356.0, 300.0).x >= 1440.0);
        assert!(inside(clamp_frame(&[MAIN], 2000.0, 500.0, 356.0, 300.0), MAIN.visible));
    }

    #[test]
    fn a_retina_sized_anchor_is_in_points_not_pixels() {
        // the same function serves a Retina display: AppKit coordinates are points, the panel's size too
        let retina = Screen { frame: Rect::new(0.0, 0.0, 1512.0, 982.0), visible: Rect::new(0.0, 0.0, 1512.0, 944.0) };
        let f = frame_beside(Rect::new(100.0, 100.0, 300.0, 200.0), &[retina], 440.0, 640.0);
        assert!(inside(f, retina.visible));
    }
}
