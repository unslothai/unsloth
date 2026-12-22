// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! GtkBox ignores child webview bounds. An overlay owns each page's allocation instead.
//! Tauri's `unstable` WindowChild path lets the main view be reparented without the
//! WindowContent resize handler's WebView -> VBox -> Window ancestry assumption.

use glib::signal::connect_raw;
use gtk::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;
use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager, Runtime, Url, Webview};
use webkit2gtk::{
    Download, DownloadExt, URIRequestExt, WebContext, WebContextExt, WebView, WebViewExt,
};

use crate::browser_webview::{download_finished, download_requested, tab_of};

#[derive(Clone, Copy)]
struct Bounds {
    position: LogicalPosition<f64>,
    size: LogicalSize<f64>,
}

struct Page {
    view: WebView,
    bounds: Rc<Cell<Bounds>>,
    handler: glib::SignalHandlerId,
}

struct Host {
    overlay: gtk::Overlay,
    pages: HashMap<String, Page>,
}

thread_local! {
    static HOST: RefCell<Option<Host>> = const { RefCell::new(None) };
    static DOWNLOAD_CONTEXTS: RefCell<Vec<glib::WeakRef<WebContext>>> = const { RefCell::new(Vec::new()) };
}

async fn on_view<R: Runtime>(
    view: &Webview<R>,
    apply: impl FnOnce(WebView) -> Result<(), String> + Send + 'static,
) -> Result<(), String> {
    let (send, receive) = tokio::sync::oneshot::channel();
    view.with_webview(move |platform| {
        let _ = send.send(apply(platform.inner()));
    })
    .map_err(|error| error.to_string())?;
    tokio::time::timeout(Duration::from_secs(5), receive)
        .await
        .map_err(|_| "GTK browser update timed out".to_string())?
        .map_err(|_| "GTK browser view closed".to_string())?
}

pub async fn install<R: Runtime>(main: &Webview<R>) -> Result<(), String> {
    on_view(main, |main| {
        HOST.with(|host| {
            let mut host = host.borrow_mut();
            if host.is_some() {
                return Ok(());
            }
            let parent = main
                .parent()
                .and_then(|parent| parent.downcast::<gtk::Box>().ok())
                .ok_or("main webview has no GTK box parent")?;
            let overlay = gtk::Overlay::new();
            overlay.set_hexpand(true);
            overlay.set_vexpand(true);
            let focused = main.has_focus();
            parent.remove(&main);
            overlay.add(&main);
            parent.pack_start(&overlay, true, true, 0);
            overlay.show_all();
            if focused {
                main.grab_focus();
            }
            *host = Some(Host {
                overlay,
                pages: HashMap::new(),
            });
            Ok(())
        })
    })
    .await
}

struct AllocationData {
    view: WebView,
    bounds: Rc<Cell<Bounds>>,
    fullscreen: Rc<Cell<bool>>,
}

// GTK passes a writable allocation; gtk-rs 0.18 does not generate this signal.
// connect_raw owns AllocationData and drops it when its handler is disconnected.
unsafe extern "C" fn position_child(
    overlay: *mut gtk::ffi::GtkOverlay,
    widget: *mut gtk::ffi::GtkWidget,
    allocation: *mut gdk::ffi::GdkRectangle,
    data: glib::ffi::gpointer,
) -> glib::ffi::gboolean {
    let data = &*(data as *const AllocationData);
    if widget != data.view.as_ptr() as *mut gtk::ffi::GtkWidget || allocation.is_null() {
        return 0;
    }
    if data.fullscreen.get() {
        *allocation = gdk::ffi::GdkRectangle {
            x: 0,
            y: 0,
            width: gtk::ffi::gtk_widget_get_allocated_width(overlay.cast()).max(1),
            height: gtk::ffi::gtk_widget_get_allocated_height(overlay.cast()).max(1),
        };
        return 1;
    }
    let Bounds { position, size } = data.bounds.get();
    *allocation = gdk::ffi::GdkRectangle {
        x: position.x.round() as i32,
        y: position.y.round() as i32,
        width: size.width.round().max(1.0) as i32,
        height: size.height.round().max(1.0) as i32,
    };
    1
}

pub async fn attach<R: Runtime>(
    page: &Webview<R>,
    position: LogicalPosition<f64>,
    size: LogicalSize<f64>,
) -> Result<(), String> {
    let label = page.label().to_string();
    on_view(page, move |view| {
        HOST.with(|host| {
            let mut host = host.borrow_mut();
            let host = host.as_mut().ok_or("GTK browser host not initialized")?;
            if host.pages.contains_key(&label) {
                return Err("GTK browser already attached".into());
            }
            let parent = view
                .parent()
                .and_then(|parent| parent.downcast::<gtk::Container>().ok())
                .ok_or("browser has no GTK parent")?;
            view.hide();
            parent.remove(&view);
            let bounds = Rc::new(Cell::new(Bounds { position, size }));
            let fullscreen = Rc::new(Cell::new(false));
            let on_fullscreen = |active| {
                let fullscreen = fullscreen.clone();
                let overlay = host.overlay.downgrade();
                move |_: &WebView| {
                    fullscreen.set(active);
                    if let Some(overlay) = overlay.upgrade() {
                        overlay.queue_resize();
                    }
                    false // Let WebKit handle the top-level window transition.
                }
            };
            view.connect_enter_fullscreen(on_fullscreen(true));
            view.connect_leave_fullscreen(on_fullscreen(false));
            let data = Box::new(AllocationData {
                view: view.clone(),
                bounds: bounds.clone(),
                fullscreen,
            });
            let handler = unsafe {
                connect_raw(
                    host.overlay.as_ptr() as *mut _,
                    c"get-child-position".as_ptr(),
                    Some(std::mem::transmute::<*const (), unsafe extern "C" fn()>(
                        position_child as *const (),
                    )),
                    Box::into_raw(data),
                )
            };
            view.set_hexpand(false);
            view.set_vexpand(false);
            host.overlay.add_overlay(&view);
            host.overlay.set_overlay_pass_through(&view, false);
            host.pages.insert(
                label,
                Page {
                    view,
                    bounds,
                    handler,
                },
            );
            host.overlay.queue_resize();
            Ok(())
        })
    })
    .await
}

pub async fn set_bounds<R: Runtime>(
    page: &Webview<R>,
    position: LogicalPosition<f64>,
    size: LogicalSize<f64>,
) -> Result<(), String> {
    let label = page.label().to_string();
    on_view(page, move |view| {
        HOST.with(|host| {
            let host = host.borrow();
            let host = host.as_ref().ok_or("GTK browser host not initialized")?;
            let page = host
                .pages
                .get(&label)
                .filter(|page| page.view == view)
                .ok_or("GTK browser not attached")?;
            page.bounds.set(Bounds { position, size });
            host.overlay.queue_resize();
            Ok(())
        })
    })
    .await
}

pub fn detach<R: Runtime>(page: &Webview<R>) -> tauri::Result<()> {
    let label = page.label().to_string();
    page.run_on_main_thread(move || {
        HOST.with(|host| {
            if let Some(host) = host.borrow_mut().as_mut() {
                if let Some(page) = host.pages.remove(&label) {
                    host.overlay.disconnect(page.handler);
                    page.view.hide();
                    if page.view.parent().as_ref() == Some(host.overlay.upcast_ref()) {
                        host.overlay.remove(&page.view);
                    }
                }
            }
        });
    })
}

/// One handler per context, which public tabs share. wry connects one per view: the oldest answers
/// for every tab, refuses them all once its own has closed, and stays failed after one failure.
pub async fn watch_downloads<R: Runtime>(page: &Webview<R>) -> Result<(), String> {
    let app = page.app_handle().clone();
    on_view(page, move |view| {
        let context = view.context().ok_or("browser has no web context")?;
        let watched = DOWNLOAD_CONTEXTS.with(|contexts| {
            let mut contexts = contexts.borrow_mut();
            contexts.retain(|known| known.upgrade().is_some());
            let watched = contexts
                .iter()
                .any(|known| known.upgrade().as_ref() == Some(&context));
            if !watched {
                contexts.push(context.downgrade());
            }
            watched
        });
        if !watched {
            context.connect_download_started(move |_, download| watch_download(&app, download));
        }
        Ok(())
    })
    .await
}

fn watch_download<R: Runtime>(app: &AppHandle<R>, download: &Download) {
    let label = download.web_view().and_then(|view| label_of(&view));
    let transfer = Rc::new(RefCell::new(Transfer::default()));
    download.connect_decide_destination({
        let (app, transfer) = (app.clone(), transfer.clone());
        move |download, suggested| {
            let staged = label
                .as_deref()
                .and_then(|label| stage(&app, label, download, suggested));
            match staged {
                Some((url, path)) => {
                    let destination = path.to_string_lossy().into_owned();
                    transfer.borrow_mut().staged = Some((url, path));
                    download.set_destination(&destination);
                }
                None => download.cancel(),
            }
            true
        }
    });
    download.connect_failed({
        let transfer = transfer.clone();
        move |_, _| transfer.borrow_mut().failed = true
    });
    let app = app.clone();
    download.connect_finished(move |_| {
        let ended = transfer.borrow_mut().end();
        if let Some((url, path, success)) = ended {
            download_finished(&app, url, Some(path), success);
        }
    });
}

#[derive(Default)]
struct Transfer {
    /// None until allowed.
    staged: Option<(Url, PathBuf)>,
    failed: bool,
}

impl Transfer {
    fn end(&mut self) -> Option<(Url, PathBuf, bool)> {
        let (url, path) = self.staged.take()?;
        Some((url, path, !self.failed))
    }
}

fn label_of(view: &WebView) -> Option<String> {
    HOST.with(|host| {
        let host = host.borrow();
        let mut pages = host.as_ref()?.pages.iter();
        pages
            .find(|(_, page)| page.view == *view)
            .map(|(label, _)| label.clone())
    })
}

/// None refuses the download.
fn stage<R: Runtime>(
    app: &AppHandle<R>,
    label: &str,
    download: &Download,
    suggested: &str,
) -> Option<(Url, PathBuf)> {
    let uri = download.request()?.uri()?;
    let url = Url::parse(&uri).ok()?;
    let page = app.get_webview(label)?;
    let mut path = PathBuf::from(suggested_name(&uri, suggested));
    download_requested(&page, tab_of(label)?, url.clone(), &mut path, false).then_some((url, path))
}

/// WebKitGTK names a `data:` download the page left unnamed after its raw contents.
fn suggested_name<'a>(uri: &str, suggested: &'a str) -> &'a str {
    let raw = uri
        .strip_prefix("data:")
        .and_then(|data| data.split_once('/'))
        .and_then(|(_, data)| data.split_once(','))
        .is_some_and(|(kind, _)| suggested.starts_with(&format!("{kind},")));
    if raw {
        "download"
    } else {
        suggested
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staged(name: &str) -> Option<(Url, PathBuf)> {
        let url = Url::parse(&format!("https://example.com/{name}")).unwrap();
        Some((url, PathBuf::from(format!("/staging/{name}"))))
    }

    #[test]
    fn a_failed_download_leaves_the_next_one_alone() {
        let mut first = Transfer {
            staged: staged("a.zip"),
            ..Transfer::default()
        };
        first.failed = true;
        assert!(!first.end().unwrap().2);
        assert!(first.end().is_none());
        let mut second = Transfer {
            staged: staged("b.zip"),
            ..Transfer::default()
        };
        let (_, path, success) = second.end().unwrap();
        assert!(success);
        assert_eq!(path, PathBuf::from("/staging/b.zip"));
    }

    #[test]
    fn a_refused_download_settles_nothing() {
        let mut refused = Transfer {
            failed: true,
            ..Transfer::default()
        };
        assert!(refused.end().is_none());
    }

    #[test]
    fn an_unnamed_data_download_is_not_named_after_its_contents() {
        assert_eq!(
            suggested_name("data:attachment/text,sometext", "text,sometext"),
            "download"
        );
        assert_eq!(
            suggested_name("data:text/csv,a,b", "report.csv"),
            "report.csv"
        );
        assert_eq!(
            suggested_name("https://example.com/text,x", "text,x"),
            "text,x"
        );
    }
}
