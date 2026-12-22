// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Tells WebView2 when nobody can see the main window. It does not follow its parent window: minimised or
//! closed to the tray, the page stayed "visible" and kept drawing. macOS and Linux webviews follow their
//! window by themselves.
#![cfg_attr(not(windows), allow(dead_code))]

/// What the page was last told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    /// Nothing yet: the page itself shows the window once it has started, and needs animation frames for it.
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

#[cfg(windows)]
pub fn install(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use tauri::Manager;
    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let parent = window.hwnd()?.0 as isize;
    window.with_webview(move |webview| follower::attach(parent as _, webview.controller()))?;
    Ok(())
}

#[cfg(windows)]
mod follower {
    use std::cell::Cell;

    use log::warn;
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2Controller, ICoreWebView2_19, COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW,
        COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL, COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC,
    };
    use windows_core::Interface;
    use windows_sys::Win32::{
        Foundation::{HWND, LPARAM, LRESULT, WPARAM},
        UI::{
            Input::KeyboardAndMouse::GetFocus,
            Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass},
            WindowsAndMessaging::{
                IsIconic, IsWindowVisible, WM_NCDESTROY, WM_SETFOCUS, WM_WINDOWPOSCHANGED,
            },
        },
    };

    use super::Page;

    const SUBCLASS_ID: usize = 0x756e_736c;

    struct Follower {
        controller: ICoreWebView2Controller,
        page: Cell<Page>,
    }

    /// On the window's own thread.
    pub fn attach(parent: HWND, controller: ICoreWebView2Controller) {
        let follower = Box::into_raw(Box::new(Follower {
            controller,
            page: Cell::new(Page::Starting),
        }));
        // SAFETY: `follower` lives until WM_NCDESTROY, the last message the window gets.
        unsafe {
            if SetWindowSubclass(parent, Some(window_proc), SUBCLASS_ID, follower as usize) == 0 {
                drop(Box::from_raw(follower));
                warn!("Could not watch the main window; its page keeps drawing while hidden");
            }
        }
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
        let result = DefSubclassProc(window, message, wparam, lparam);
        match message {
            // Every show, hide, minimise and restore ends in one, whoever asked for it.
            WM_WINDOWPOSCHANGED => (*(follower as *const Follower)).follow(window),
            WM_NCDESTROY => {
                RemoveWindowSubclass(window, Some(window_proc), SUBCLASS_ID);
                drop(Box::from_raw(follower as *mut Follower));
            }
            _ => {}
        }
        result
    }

    impl Follower {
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
            if let Err(error) = self.controller.SetIsVisible(shown) {
                // Tried again on the next window change.
                self.page.set(was);
                warn!("Could not tell the page it is shown={shown}: {error}");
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
}

#[cfg(test)]
mod tests {
    use super::Page;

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
