// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Reloads the main window when its renderer process dies; the backend lives in another process
//! and is left running. WebKitGTK and WebView2 otherwise leave the window blank.

use log::{info, warn};
use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};
use tauri::Manager;

const MANUAL_RELOAD: &str = if cfg!(target_os = "macos") {
    "View > Reload Window"
} else {
    "Ctrl+Shift+R"
};

/// A page that dies on every load would otherwise reload forever.
const MAX_RELOADS: usize = 3;
const RELOAD_WINDOW: Duration = Duration::from_secs(60);

#[derive(Debug, PartialEq, Eq)]
enum Recovery {
    Reload,
    GiveUp,
}

#[derive(Default)]
pub struct RendererRecovery(Mutex<VecDeque<Instant>>);

impl RendererRecovery {
    fn note_crash(&self, now: Instant) -> Recovery {
        let mut recent = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        while recent
            .front()
            .is_some_and(|at| now.duration_since(*at) >= RELOAD_WINDOW)
        {
            recent.pop_front();
        }
        if recent.len() >= MAX_RELOADS {
            return Recovery::GiveUp;
        }
        recent.push_back(now);
        Recovery::Reload
    }

    fn reset(&self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

fn renderer_terminated(app: &tauri::AppHandle, detail: &str) {
    let recovery = app
        .try_state::<RendererRecovery>()
        .map_or(Recovery::Reload, |state| state.note_crash(Instant::now()));
    match recovery {
        Recovery::Reload => {
            warn!("Renderer process ended ({detail}); reloading the main window");
            reload_main_window(app);
        }
        Recovery::GiveUp => warn!(
            "Renderer process ended ({detail}) after {MAX_RELOADS} reloads in {}s; not reloading again. {MANUAL_RELOAD} reloads the window",
            RELOAD_WINDOW.as_secs()
        ),
    }
}

/// Handled outside the page, so it works with no renderer.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn reload_requested(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<RendererRecovery>() {
        state.reset();
    }
    info!("Reload requested; reloading the main window");
    reload_main_window(app);
}

fn reload_main_window(app: &tauri::AppHandle) {
    let app = app.clone();
    // Callers are inside WebView or GTK callbacks; reload outside them.
    tauri::async_runtime::spawn(async move {
        // Not get_webview_window: that is None while browser views are children of the window.
        let Some(webview) = app.get_webview("main") else {
            warn!("Could not reload the main window: it no longer exists");
            return;
        };
        if let Err(error) = webview.reload() {
            warn!("Could not reload the main window: {error}");
        }
    });
}

/// Replaces Tauri's unbounded reload: browser pages keep it, the main window gets the limit.
#[cfg(target_os = "macos")]
pub fn web_content_terminated(webview: &tauri::Webview) {
    if webview.label() == "main" {
        renderer_terminated(webview.app_handle(), "WebContent process terminated");
    } else if let Err(error) = webview.reload() {
        warn!("Could not reload webview {}: {error}", webview.label());
    }
}

/// On Linux a page shares its thread with Studio, so one in an endless loop freezes the whole
/// window, with its Close button. The shell still runs and asks what to do. GTK and WebKit call all
/// of this on the main thread.
#[cfg(target_os = "linux")]
mod stuck_page {
    use super::{is_reload_key, RendererRecovery};
    use crate::frozen_chat;
    use gtk::prelude::*;
    use log::{info, warn};
    use std::cell::RefCell;
    use std::time::Duration;
    use tauri::Manager;
    use webkit2gtk::{WebView, WebViewExt};

    /// The question comes back this long after Wait: WebKit reports a hang only once.
    const ASK_AGAIN: Duration = Duration::from_secs(30);

    #[derive(Default)]
    struct StuckPage {
        view: Option<WebView>,
        older_note: Option<String>,
        dialog: Option<gtk::MessageDialog>,
        ask_again: Option<glib::SourceId>,
    }

    thread_local! {
        static STUCK: RefCell<StuckPage> = RefCell::default();
    }

    pub fn responsive_changed(app: &tauri::AppHandle, view: &WebView) {
        if !view.is_web_process_responsive() {
            let older_note = frozen_chat::save(app);
            STUCK.with_borrow_mut(|stuck| {
                stuck.view = Some(view.clone());
                stuck.older_note = older_note;
            });
            ask(app, view);
            return;
        }
        let older_note = STUCK.with_borrow_mut(|stuck| stuck.older_note.take());
        if forget().is_some() {
            info!("The page answers again");
            frozen_chat::take_back(app, older_note);
        }
    }

    pub fn forget() -> Option<WebView> {
        let stuck = STUCK.take();
        if let Some(timer) = stuck.ask_again {
            timer.remove();
        }
        close(stuck.dialog);
        stuck.view
    }

    pub fn reload(app: &tauri::AppHandle) -> bool {
        // First, because WebKit says that the page answers once its process is gone.
        let Some(view) = forget() else {
            return false;
        };
        if let Some(state) = app.try_state::<RendererRecovery>() {
            state.reset();
        }
        info!("Reload requested; ending the page that stopped answering");
        view.terminate_web_process();
        true
    }

    fn ask(app: &tauri::AppHandle, view: &WebView) {
        warn!("The page stopped answering; asking whether to reload");
        // GTK's own dialog: the dialog plugin can't close one that is open.
        let dialog = gtk::MessageDialog::builder()
            .title("Unsloth")
            .message_type(gtk::MessageType::Warning)
            .text("Unsloth isn't responding.")
            .secondary_text(
                "A page in this chat may be stuck. Reloading keeps your model, downloads and \
                 training running. A temporary chat is lost.",
            )
            .destroy_with_parent(true)
            .build();
        dialog.set_transient_for(view.toplevel().and_downcast_ref::<gtk::Window>());
        dialog.add_button("Wait", gtk::ResponseType::Cancel);
        dialog.add_button("Reload", gtk::ResponseType::Accept);
        dialog.set_default_response(gtk::ResponseType::Cancel);
        let handle = app.clone();
        dialog.connect_response(move |_, response| {
            if response == gtk::ResponseType::Accept {
                reload(&handle);
            } else {
                wait(&handle);
            }
        });
        let handle = app.clone();
        dialog.connect_key_press_event(move |_, event| {
            if is_reload_key(event) && reload(&handle) {
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        dialog.show();
        STUCK.with_borrow_mut(|stuck| stuck.dialog = Some(dialog));
    }

    fn wait(app: &tauri::AppHandle) {
        close(STUCK.with_borrow_mut(|stuck| stuck.dialog.take()));
        let app = app.clone();
        let timer = glib::timeout_add_local_once(ASK_AGAIN, move || {
            let view = STUCK.with_borrow_mut(|stuck| {
                stuck.ask_again = None;
                stuck.view.clone()
            });
            if let Some(view) = view {
                ask(&app, &view);
            }
        });
        STUCK.with_borrow_mut(|stuck| stuck.ask_again = Some(timer));
    }

    fn close(dialog: Option<gtk::MessageDialog>) {
        if let Some(dialog) = dialog {
            // SAFETY: nothing uses the dialog after this.
            unsafe { dialog.destroy() };
        }
    }
}

/// `key` is the character the key produces. A layout with no Latin R falls back to the key's
/// position (`hardware_r`); an ASCII key never does, or Dvorak's P would reload.
#[cfg(any(target_os = "linux", test))]
fn is_reload_chord(
    key: Option<char>,
    hardware_r: bool,
    ctrl: bool,
    shift: bool,
    alt: bool,
) -> bool {
    let is_r = match key {
        Some(key) if key.is_ascii() => key.eq_ignore_ascii_case(&'r'),
        _ => hardware_r,
    };
    is_r && ctrl && shift && !alt
}

#[cfg(target_os = "linux")]
fn is_reload_key(event: &gdk::EventKey) -> bool {
    // The X11/xkb keycode of the key labelled R on a US keyboard.
    const HARDWARE_R: u16 = 27;

    let state = event.state();
    is_reload_chord(
        event.keyval().to_unicode(),
        event.hardware_keycode() == HARDWARE_R,
        state.contains(gdk::ModifierType::CONTROL_MASK),
        state.contains(gdk::ModifierType::SHIFT_MASK),
        state.contains(gdk::ModifierType::MOD1_MASK),
    )
}

#[cfg(target_os = "linux")]
pub fn install(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use crate::frozen_chat;
    use gtk::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use webkit2gtk::WebViewExt;

    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let handle = app.handle().clone();
    // Identity only, never dereferenced.
    let main_view = Arc::new(AtomicUsize::new(0));
    let main_view_set = main_view.clone();
    window.with_webview(move |webview| {
        let view = webview.inner();
        main_view_set.store(view.as_ptr() as usize, Ordering::Relaxed);
        let app = handle.clone();
        view.connect_uri_notify(move |view| {
            frozen_chat::address_changed(&app, &view.uri().unwrap_or_default());
        });
        let app = handle.clone();
        view.connect_is_web_process_responsive_notify(move |view| {
            stuck_page::responsive_changed(&app, view);
        });
        view.connect_web_process_terminated(move |_, reason| {
            stuck_page::forget();
            // The page that ended it would start again otherwise.
            frozen_chat::save(&handle);
            renderer_terminated(&handle, &format!("WebKit web process: {reason:?}"));
        });
    })?;
    let handle = app.handle().clone();
    // On the window, not the page: key events reach it first, and a dead renderer handles none.
    window
        .gtk_window()?
        .connect_key_press_event(move |window, event| {
            // Browser panel pages share this window and keep the chord.
            let main = main_view.load(Ordering::Relaxed);
            let other_view_focused = window.focused_widget().is_some_and(|focus| {
                main != 0 && focus.is::<webkit2gtk::WebView>() && focus.as_ptr() as usize != main
            });
            if !other_view_focused && is_reload_key(event) {
                if !stuck_page::reload(&handle) {
                    reload_requested(&handle);
                }
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
    Ok(())
}

/// WebView2 reloads on Ctrl+Shift+R itself; the key is watched only to clear the reload limit.
#[cfg(windows)]
pub fn install(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2Controller, COREWEBVIEW2_PROCESS_FAILED_KIND,
        COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED,
    };
    use webview2_com::{AcceleratorKeyPressedEventHandler, ProcessFailedEventHandler};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyState, VK_CONTROL, VK_MENU, VK_R, VK_SHIFT,
    };

    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let handle = app.handle().clone();
    let reload_handle = app.handle().clone();
    window.with_webview(move |webview| unsafe {
        // The explicit type makes dependency version mismatches fail here.
        let controller: ICoreWebView2Controller = webview.controller();
        // Never marked handled: WebView2 still performs the reload.
        let reload_key_handler =
            AcceleratorKeyPressedEventHandler::create(Box::new(move |_, event_args| {
                let Some(event_args) = event_args else {
                    return Ok(());
                };
                let mut virtual_key = 0;
                event_args.VirtualKey(&mut virtual_key)?;
                let control_down = GetKeyState(i32::from(VK_CONTROL)) < 0;
                let shift_down = GetKeyState(i32::from(VK_SHIFT)) < 0;
                // AltGr reports as Ctrl+Alt.
                let alt_down = GetKeyState(i32::from(VK_MENU)) < 0;
                if virtual_key == u32::from(VK_R) && control_down && shift_down && !alt_down {
                    if let Some(state) = reload_handle.try_state::<RendererRecovery>() {
                        state.reset();
                    }
                }
                Ok(())
            }));
        let mut reload_key_token = 0;
        if let Err(error) =
            controller.add_AcceleratorKeyPressed(&reload_key_handler, &mut reload_key_token)
        {
            warn!("Could not watch the Windows WebView for manual reloads: {error}");
        }
        let core_webview = match controller.CoreWebView2() {
            Ok(core_webview) => core_webview,
            Err(error) => {
                warn!("Could not watch the Windows WebView for renderer crashes: {error}");
                return;
            }
        };
        let handler = ProcessFailedEventHandler::create(Box::new(move |_, event_args| {
            let Some(event_args) = event_args else {
                return Ok(());
            };
            let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND::default();
            event_args.ProcessFailedKind(&mut kind)?;
            // WebView2 recovers the other process kinds itself.
            if kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED {
                renderer_terminated(&handle, "WebView2 render process exited");
            } else {
                info!(
                    "WebView2 process failed (kind {}); no reload needed",
                    kind.0
                );
            }
            Ok(())
        }));
        let mut token = 0;
        if let Err(error) = core_webview.add_ProcessFailed(&handler, &mut token) {
            warn!("Could not watch the Windows WebView for renderer crashes: {error}");
        }
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reloads_until_the_limit_then_gives_up() {
        let recovery = RendererRecovery::default();
        let start = Instant::now();
        for crash in 0..MAX_RELOADS {
            let at = start + Duration::from_secs(crash as u64);
            assert_eq!(recovery.note_crash(at), Recovery::Reload, "crash {crash}");
        }
        let at = start + Duration::from_secs(MAX_RELOADS as u64);
        assert_eq!(recovery.note_crash(at), Recovery::GiveUp);
        // A refused crash is not a reload, so it must not extend the lockout.
        assert_eq!(recovery.note_crash(start + RELOAD_WINDOW), Recovery::Reload);
    }

    #[test]
    fn crashes_spread_over_time_always_reload() {
        let recovery = RendererRecovery::default();
        let start = Instant::now();
        for crash in 0..10 {
            let at = start + RELOAD_WINDOW * crash;
            assert_eq!(recovery.note_crash(at), Recovery::Reload, "crash {crash}");
        }
    }

    #[test]
    fn a_requested_reload_clears_the_limit() {
        let recovery = RendererRecovery::default();
        let now = Instant::now();
        for _ in 0..MAX_RELOADS {
            recovery.note_crash(now);
        }
        assert_eq!(recovery.note_crash(now), Recovery::GiveUp);
        recovery.reset();
        assert_eq!(recovery.note_crash(now), Recovery::Reload);
    }

    #[test]
    fn only_ctrl_shift_r_is_the_reload_chord() {
        assert!(is_reload_chord(Some('R'), true, true, true, false));
        assert!(is_reload_chord(Some('r'), true, true, true, false));
        // Dvorak: R is typed on another key.
        assert!(is_reload_chord(Some('r'), false, true, true, false));
        // Ctrl+R, Shift+R and AltGr combinations stay with the page.
        assert!(!is_reload_chord(Some('r'), true, true, false, false));
        assert!(!is_reload_chord(Some('R'), true, false, true, false));
        assert!(!is_reload_chord(Some('R'), true, true, true, true));
        assert!(!is_reload_chord(Some('t'), false, true, true, false));
    }

    #[test]
    fn the_key_position_only_counts_without_a_latin_letter() {
        // Dvorak: the key in R's position types P.
        assert!(!is_reload_chord(Some('P'), true, true, true, false));
        // Cyrillic: the same key types a non-Latin letter.
        assert!(is_reload_chord(Some('\u{41a}'), true, true, true, false));
        assert!(is_reload_chord(None, true, true, true, false));
        assert!(!is_reload_chord(Some('\u{41a}'), false, true, true, false));
    }
}
