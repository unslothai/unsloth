// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! WebView2, unlike the macOS and Linux webviews, does not follow window visibility.
#![cfg_attr(not(windows), allow(dead_code))]

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    /// Not told yet: the page needs animation frames to show its window.
    Starting,
    Shown,
    Hidden,
}

impl Page {
    fn after(self, on_screen: bool) -> Self {
        match (self, on_screen) {
            (_, true) => Self::Shown,
            (Self::Starting, false) => Self::Starting,
            (_, false) => Self::Hidden,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

impl Rect {
    fn new(left: i32, top: i32, right: i32, bottom: i32) -> Option<Self> {
        (left < right && top < bottom).then_some(Self {
            left,
            top,
            right,
            bottom,
        })
    }

    fn common(self, other: Self) -> Option<Self> {
        Self::new(
            self.left.max(other.left),
            self.top.max(other.top),
            self.right.min(other.right),
            self.bottom.min(other.bottom),
        )
    }

    /// The parts of `self` that `other` leaves free.
    fn without(self, other: Self) -> impl Iterator<Item = Self> {
        let parts = match self.common(other) {
            None => [Some(self), None, None, None],
            Some(hit) => [
                Self::new(self.left, self.top, self.right, hit.top),
                Self::new(self.left, hit.bottom, self.right, self.bottom),
                Self::new(self.left, hit.top, hit.left, hit.bottom),
                Self::new(hit.right, hit.top, self.right, hit.bottom),
            ],
        };
        parts.into_iter().flatten()
    }
}

fn covered_by(window: Rect, above: impl IntoIterator<Item = Rect>) -> bool {
    let mut free = vec![window];
    for rect in above {
        free = free
            .into_iter()
            .flat_map(|part| part.without(rect))
            .collect();
        if free.is_empty() {
            return true;
        }
    }
    false
}

#[cfg(windows)]
const COVERED_EVENT: &str = "main-window-covered";
#[cfg(windows)]
static COVERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
#[tauri::command]
pub fn main_window_covered() -> bool {
    COVERED.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(windows)]
pub fn install(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use tauri::Manager;
    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let parent = window.hwnd()?.0 as isize;
    let handle = app.handle().clone();
    window.with_webview(move |webview| {
        follower::attach(parent as _, webview.controller(), handle);
    })?;
    Ok(())
}

/// Call around each picture of the page: a hidden one is drawn from `begins` until the last ends.
/// True if it has yet to paint.
#[cfg(windows)]
pub async fn picture<R: tauri::Runtime>(webview: &tauri::Webview<R>, begins: bool) -> bool {
    let Ok(window) = webview.window().hwnd().map(|window| window.0 as isize) else {
        return false;
    };
    let (sender, drawn) = tokio::sync::oneshot::channel();
    let asked = webview.with_webview(move |_| {
        let _ = sender.send(follower::picture(window as _, begins));
    });
    asked.is_ok() && drawn.await.unwrap_or(false)
}

#[cfg(windows)]
mod follower {
    use std::{cell::Cell, sync::atomic::Ordering};

    use log::warn;
    use tauri::{AppHandle, Emitter};
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2Controller, ICoreWebView2_19, COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW,
        COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL, COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC,
    };
    use windows_core::Interface;
    use windows_sys::Win32::{
        Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::{
            Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS},
            Gdi::{
                GetMonitorInfoW, GetWindowRgnBox, MonitorFromWindow, MONITORINFO,
                MONITOR_DEFAULTTONEAREST, RGN_ERROR,
            },
        },
        UI::{
            Input::KeyboardAndMouse::GetFocus,
            Shell::{DefSubclassProc, GetWindowSubclass, RemoveWindowSubclass, SetWindowSubclass},
            WindowsAndMessaging::{
                GetForegroundWindow, GetLayeredWindowAttributes, GetWindow, GetWindowLongW,
                IsIconic, IsWindowVisible, IsZoomed, KillTimer, SetTimer, GWL_EXSTYLE, GWL_STYLE,
                GW_HWNDPREV, LWA_ALPHA, LWA_COLORKEY, SIZE_MINIMIZED, WA_INACTIVE, WM_ACTIVATE,
                WM_NCDESTROY, WM_SETFOCUS, WM_SIZE, WM_TIMER, WM_WINDOWPOSCHANGED, WS_EX_LAYERED,
                WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
                WS_POPUP,
            },
        },
    };

    use super::{covered_by, Page, Rect, COVERED, COVERED_EVENT};

    const SUBCLASS_ID: usize = 0x756e_736c;
    /// Nothing tells a window that others cover it, so an inactive one polls, faster while covered.
    const COVER_TIMER: usize = SUBCLASS_ID;
    const COVER_CHECK_MS: u32 = 1000;
    const COVERED_CHECK_MS: u32 = 250;
    /// Windows can close while the list is read: never walk it for ever.
    const MAX_WINDOWS_ABOVE: usize = 2000;

    struct Follower {
        controller: ICoreWebView2Controller,
        page: Cell<Page>,
        pictures: Cell<u32>,
        app: AppHandle,
    }

    /// SetWindowSubclass only works on the window's own thread.
    pub fn attach(parent: HWND, controller: ICoreWebView2Controller, app: AppHandle) {
        let follower = Box::into_raw(Box::new(Follower {
            controller,
            page: Cell::new(Page::Starting),
            pictures: Cell::new(0),
            app,
        }));
        // SAFETY: `follower` lives until WM_NCDESTROY, the last message the window gets.
        unsafe {
            if SetWindowSubclass(parent, Some(window_proc), SUBCLASS_ID, follower as usize) == 0 {
                drop(Box::from_raw(follower));
                warn!("Could not watch the main window; its page keeps drawing while hidden");
                return;
            }
            // It may start behind other windows; the first check ends the timer if it is active.
            SetTimer(parent, COVER_TIMER, COVER_CHECK_MS, None);
        }
    }

    /// On the window's own thread, like `attach`.
    pub fn picture(window: HWND, begins: bool) -> bool {
        let mut follower = 0;
        // SAFETY: a window that still has the subclass still has its `Follower`.
        unsafe {
            GetWindowSubclass(window, Some(window_proc), SUBCLASS_ID, &mut follower) != 0
                && (*(follower as *const Follower)).picture(begins)
        }
    }

    unsafe fn attribute<T: Default>(window: HWND, which: i32) -> Option<T> {
        let mut value = T::default();
        let size = std::mem::size_of::<T>() as u32;
        (DwmGetWindowAttribute(window, which as u32, (&raw mut value).cast(), size) == 0)
            .then_some(value)
    }

    /// What is on screen, without the invisible resize borders.
    unsafe fn frame(window: HWND) -> Option<Rect> {
        let r: RECT = attribute(window, DWMWA_EXTENDED_FRAME_BOUNDS)?;
        let frame = Rect::new(r.left, r.top, r.right, r.bottom)?;
        if IsZoomed(window) == 0 {
            return Some(frame);
        }
        // A maximised window can reach past its screen.
        let mut screen = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if GetMonitorInfoW(
            MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST),
            &mut screen,
        ) == 0
        {
            return Some(frame);
        }
        let work = screen.rcWork;
        frame.common(Rect::new(work.left, work.top, work.right, work.bottom)?)
    }

    /// Another virtual desktop, or a suspended app: there, but not drawn.
    unsafe fn cloaked(window: HWND) -> bool {
        attribute::<u32>(window, DWMWA_CLOAKED).is_some_and(|reason| reason != 0)
    }

    unsafe fn hides_what_is_below(window: HWND) -> bool {
        let style = GetWindowLongW(window, GWL_EXSTYLE) as u32;
        if IsWindowVisible(window) == 0
            || IsIconic(window) != 0
            || style & (WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW) != 0
            || cloaked(window)
        {
            return false;
        }
        // Overlays have see-through parts that no style tells.
        if GetWindowLongW(window, GWL_STYLE) as u32 & WS_POPUP != 0
            && style & (WS_EX_TOPMOST | WS_EX_NOREDIRECTIONBITMAP) != 0
        {
            return false;
        }
        // A window cut to a shape is smaller than its frame.
        if GetWindowRgnBox(window, &mut RECT::default()) != RGN_ERROR {
            return false;
        }
        if style & WS_EX_LAYERED == 0 {
            return true;
        }
        let (mut key, mut alpha, mut flags) = (0, 0, 0);
        GetLayeredWindowAttributes(window, &mut key, &mut alpha, &mut flags) != 0
            && flags & LWA_COLORKEY == 0
            && (flags & LWA_ALPHA == 0 || alpha == u8::MAX)
    }

    unsafe fn is_covered(window: HWND) -> bool {
        if cloaked(window) {
            return true;
        }
        let Some(own) = frame(window) else {
            return false;
        };
        let above = std::iter::successors(Some(GetWindow(window, GW_HWNDPREV)), |above| {
            Some(GetWindow(*above, GW_HWNDPREV))
        })
        .take_while(|above| !above.is_null())
        .take(MAX_WINDOWS_ABOVE)
        .filter(|above| hides_what_is_below(*above))
        .filter_map(|above| frame(above));
        covered_by(own, above)
    }

    unsafe extern "system" fn window_proc(
        window: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
        _id: usize,
        follower: usize,
    ) -> LRESULT {
        // Before the webview is handed the focus, which it refuses while hidden.
        if message == WM_SETFOCUS {
            (*(follower as *const Follower)).follow(window);
        }
        if message == WM_TIMER && wparam == COVER_TIMER {
            (*(follower as *const Follower)).look_for_cover(window);
            return 0;
        }
        let lparam = if message == WM_SIZE && wparam == SIZE_MINIMIZED as usize {
            (*(follower as *const Follower))
                .page_size()
                .unwrap_or(lparam)
        } else {
            lparam
        };
        let result = DefSubclassProc(window, message, wparam, lparam);
        match message {
            WM_ACTIVATE => {
                let active = wparam as u32 & 0xffff != WA_INACTIVE;
                (*(follower as *const Follower)).activated(window, active);
            }
            // Every show, hide, minimise and restore ends in one, whoever asked for it.
            WM_WINDOWPOSCHANGED => (*(follower as *const Follower)).follow(window),
            WM_NCDESTROY => {
                KillTimer(window, COVER_TIMER);
                RemoveWindowSubclass(window, Some(window_proc), SUBCLASS_ID);
                drop(Box::from_raw(follower as *mut Follower));
            }
            _ => {}
        }
        result
    }

    impl Follower {
        /// Tauri gives the page the size in WM_SIZE, which for a minimised window is that of a title
        /// bar. Pictures of the page and web pages opened meanwhile need the size it has.
        unsafe fn page_size(&self) -> Option<LPARAM> {
            let mut bounds = Default::default();
            self.controller.Bounds(&mut bounds).ok()?;
            let (width, height) = (bounds.right - bounds.left, bounds.bottom - bounds.top);
            Some((((height & 0xffff) << 16) | (width & 0xffff)) as LPARAM)
        }

        unsafe fn picture(&self, begins: bool) -> bool {
            let others = self.pictures.get().saturating_sub(u32::from(!begins));
            self.pictures.set(others + u32::from(begins));
            let hidden = self.page.get() == Page::Hidden;
            if hidden && others == 0 {
                let _ = self.controller.SetIsVisible(begins);
            }
            hidden && begins
        }

        unsafe fn activated(&self, window: HWND, active: bool) {
            if active {
                self.tell_covered(false);
                // Not told: the timer tries again.
                if !COVERED.load(Ordering::SeqCst) {
                    KillTimer(window, COVER_TIMER);
                }
            } else {
                SetTimer(window, COVER_TIMER, COVER_CHECK_MS, None);
            }
        }

        unsafe fn look_for_cover(&self, window: HWND) {
            if GetForegroundWindow() == window {
                self.activated(window, true);
            } else if self.page.get() == Page::Shown {
                let covered = is_covered(window);
                if self.tell_covered(covered) {
                    let pause = if covered {
                        COVERED_CHECK_MS
                    } else {
                        COVER_CHECK_MS
                    };
                    SetTimer(window, COVER_TIMER, pause, None);
                }
            }
        }

        fn tell_covered(&self, covered: bool) -> bool {
            if COVERED.swap(covered, Ordering::SeqCst) == covered {
                return false;
            }
            if let Err(error) = self.app.emit_to("main", COVERED_EVENT, covered) {
                COVERED.store(!covered, Ordering::SeqCst);
                warn!("Could not tell the page it is covered={covered}: {error}");
                return false;
            }
            true
        }

        unsafe fn follow(&self, window: HWND) {
            let was = self.page.get();
            let page = was.after(IsWindowVisible(window) != 0 && IsIconic(window) == 0);
            if page == was {
                return;
            }
            // First: the calls below can bring this window's messages back in here.
            self.page.set(page);
            if was == Page::Starting {
                return;
            }
            let shown = page == Page::Shown;
            // Hidden during a picture: the end of the picture hides the page.
            let drawn = shown || self.pictures.get() > 0;
            if let Err(error) = self.controller.SetIsVisible(drawn) {
                self.page.set(was);
                warn!("Could not tell the page it is shown={drawn}: {error}");
                return;
            }
            let level = if shown {
                COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL
            } else {
                COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW
            };
            // Older runtimes have no memory target; hiding the page is what counts.
            if let Ok(view) = self
                .controller
                .CoreWebView2()
                .and_then(|view| view.cast::<ICoreWebView2_19>())
            {
                let _ = view.SetMemoryUsageTargetLevel(level);
            }
            if shown && GetFocus() == window {
                let _ = self
                    .controller
                    .MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::ptr::{null, null_mut};

        use windows_sys::Win32::{
            Graphics::Gdi::{CreateEllipticRgn, SetWindowRgn},
            UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, SetLayeredWindowAttributes, WS_OVERLAPPEDWINDOW,
                WS_VISIBLE,
            },
        };

        use super::*;

        unsafe fn open(style: u32, ex_style: u32) -> HWND {
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            let (at, size) = (200, 300);
            let window = CreateWindowExW(
                ex_style,
                class.as_ptr(),
                null(),
                style,
                at,
                at,
                size,
                size,
                null_mut(),
                null_mut(),
                null_mut(),
                null(),
            );
            assert!(!window.is_null());
            window
        }

        #[test]
        fn only_a_window_that_shows_nothing_through_it_hides_what_is_below() {
            const PLAIN: u32 = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
            const POPUP: u32 = WS_POPUP | WS_VISIBLE;
            for (style, ex_style, hides) in [
                (PLAIN, 0, true),
                (PLAIN, WS_EX_TOPMOST, true),
                (PLAIN, WS_EX_NOREDIRECTIONBITMAP, true),
                (POPUP, 0, true),
                (WS_OVERLAPPEDWINDOW, 0, false),
                (PLAIN, WS_EX_TOOLWINDOW, false),
                (PLAIN, WS_EX_LAYERED, false),
                (POPUP, WS_EX_TOPMOST, false),
                (POPUP, WS_EX_NOREDIRECTIONBITMAP, false),
            ] {
                // SAFETY: the window is this thread's own.
                unsafe {
                    let window = open(style, ex_style);
                    let found = hides_what_is_below(window);
                    DestroyWindow(window);
                    assert_eq!(found, hides, "style {style:#x}, extended {ex_style:#x}");
                }
            }
            // SAFETY: as above; the system owns the region once it is set.
            unsafe {
                // Without a title bar: Windows cuts a layered window that has one to its rounded corners.
                let window = open(POPUP, WS_EX_LAYERED);
                for (alpha, hides) in [(u8::MAX, true), (200, false)] {
                    SetLayeredWindowAttributes(window, 0, alpha, LWA_ALPHA);
                    assert_eq!(hides_what_is_below(window), hides, "alpha {alpha}");
                }
                DestroyWindow(window);
                let window = open(PLAIN, 0);
                SetWindowRgn(window, CreateEllipticRgn(0, 0, 300, 300), 0);
                assert!(!hides_what_is_below(window), "cut to a shape");
                DestroyWindow(window);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{covered_by, Page, Rect};

    fn rect(left: i32, top: i32, right: i32, bottom: i32) -> Rect {
        Rect::new(left, top, right, bottom).expect("a rectangle")
    }

    #[test]
    fn a_window_is_covered_only_when_nothing_of_it_is_left_in_sight() {
        let own = rect(100, 100, 900, 700);
        assert!(!covered_by(own, []));
        assert!(covered_by(own, [own]));
        assert!(covered_by(own, [rect(0, 0, 2880, 1800)]));
        for one_px_short in [
            rect(101, 0, 2880, 1800),
            rect(0, 101, 2880, 1800),
            rect(0, 0, 899, 1800),
            rect(0, 0, 2880, 699),
        ] {
            assert!(!covered_by(own, [one_px_short]), "{one_px_short:?}");
        }
        let (left, right) = (rect(0, 0, 500, 1800), rect(500, 0, 2880, 1800));
        assert!(covered_by(own, [left, rect(3000, 0, 3100, 10), right]));
        assert!(covered_by(own, [right, left]));
        assert!(!covered_by(own, [left, rect(501, 0, 2880, 1800)]));
    }

    #[test]
    fn a_window_in_the_middle_leaves_the_four_sides() {
        let own = rect(0, 0, 100, 100);
        let hole = rect(40, 40, 60, 60);
        assert!(!covered_by(own, [hole]));
        let sides = [
            rect(0, 0, 100, 40),
            rect(0, 60, 100, 100),
            rect(0, 40, 40, 60),
            rect(60, 40, 100, 60),
        ];
        assert_eq!(own.without(hole).collect::<Vec<_>>(), sides);
        assert!(covered_by(own, [hole].into_iter().chain(sides)));
        assert!(Rect::new(5, 0, 5, 10).is_none());
    }

    #[test]
    fn the_page_is_left_alone_until_its_window_first_appears() {
        assert_eq!(Page::Starting.after(false), Page::Starting);
        assert_eq!(Page::Starting.after(true), Page::Shown);
    }

    #[test]
    fn it_follows_every_later_change_and_a_repeat_changes_nothing() {
        for page in [Page::Shown, Page::Hidden] {
            for on_screen in [true, false] {
                let next = page.after(on_screen);
                assert_eq!(next == Page::Shown, on_screen);
                assert_eq!(next.after(on_screen), next);
            }
        }
    }
}
