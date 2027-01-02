//! Extra windows that each open on one chat. They run the page as the web app does: no shell
//! command, plugin permission or menu state reaches them (main.rs and capabilities allow only "main").

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use tauri::webview::{DownloadEvent, NewWindowResponse};
use tauri::{AppHandle, Manager, Url, Webview, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;

/// The page reads this label too (api-base.ts).
const LABEL_PREFIX: &str = "chat-";

/// The lock keeps two requests from picking the same label.
static OPENING: Mutex<()> = Mutex::new(());

pub fn is_chat_window(label: &str) -> bool {
    label
        .strip_prefix(LABEL_PREFIX)
        .is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
}

/// Reuses numbers, so each window's saved size and position are too.
fn free_label(taken: impl Fn(&str) -> bool) -> String {
    (1..)
        .map(|number| format!("{LABEL_PREFIX}{number}"))
        .find(|label| !taken(label))
        .expect("labels do not run out")
}

fn is_chat_path(path: &str) -> bool {
    path == "/chat" || path.starts_with("/chat?")
}

fn own_chat_path(url: &Url, home: &Url) -> Option<String> {
    let ours = url.scheme() == home.scheme()
        && url.host_str() == home.host_str()
        && url.port_or_known_default() == home.port_or_known_default();
    let path = match url.query() {
        Some(query) => format!("{}?{query}", url.path()),
        None => url.path().to_string(),
    };
    (ours && is_chat_path(&path)).then_some(path)
}

/// Async: building a window in a synchronous command deadlocks on Windows.
#[tauri::command]
pub async fn open_chat_window(app: AppHandle, path: String) -> Result<(), String> {
    open(&app, &path)
}

/// Never on the main thread: it waits there for the window.
fn open(app: &AppHandle, path: &str) -> Result<(), String> {
    if !is_chat_path(path) {
        return Err("Only a chat can open in its own window.".to_string());
    }
    let _opening = OPENING.lock().unwrap_or_else(|held| held.into_inner());
    let home = app
        .get_webview("main")
        .ok_or("The main window is gone.")?
        .url()
        .map_err(|error| error.to_string())?;
    let label = free_label(|label| app.get_window(label).is_some());
    let link_app = app.clone();
    // macOS does not say where a finished download went.
    let saving: Mutex<HashMap<String, PathBuf>> = Mutex::default();
    let builder = WebviewWindowBuilder::new(app, label, WebviewUrl::App(path.into()))
        .title("Unsloth")
        .inner_size(1040.0, 780.0)
        .min_inner_size(420.0, 400.0)
        .disable_drag_drop_handler()
        .on_document_title_changed(|window, title| {
            let _ = window.set_title(&title);
        })
        .on_new_window(move |url, _features| {
            let app = link_app.clone();
            if let Some(path) = own_chat_path(&url, &home) {
                tauri::async_runtime::spawn_blocking(move || {
                    if let Err(error) = open(&app, &path) {
                        log::warn!("Could not open a chat window: {error}");
                    }
                });
            } else if matches!(url.scheme(), "http" | "https" | "mailto") {
                if let Err(error) = app.opener().open_url(url.as_str(), None::<&str>) {
                    log::warn!("Could not open a link: {error}");
                }
            }
            NewWindowResponse::Deny
        })
        // WebKit drops a download that has no handler.
        .on_download(move |webview, event| {
            let mut saving = saving.lock().unwrap_or_else(|held| held.into_inner());
            match event {
                DownloadEvent::Requested { url, destination } => {
                    saving.insert(url.to_string(), destination.clone());
                }
                DownloadEvent::Finished { url, path, success } => {
                    let path = saving.remove(url.as_str()).or(path);
                    if let Some(path) = path.filter(|_| success) {
                        crate::saved_files::announce_in(&webview, &path);
                    }
                }
                _ => {}
            }
            true
        });
    // Elsewhere the theme is the whole app's, so setting it would pin the main window's.
    #[cfg(windows)]
    let builder = builder.theme(
        app.get_window("main")
            .and_then(|window| window.theme().ok()),
    );
    let window = builder.build().map_err(|error| error.to_string())?;
    #[cfg(target_os = "linux")]
    if let Err(error) = crate::setup_linux_media_permissions(&window) {
        log::warn!("Could not set up media for a chat window: {error}");
    }
    let _ = window.set_focus();
    Ok(())
}

fn all(app: &AppHandle) -> impl Iterator<Item = WebviewWindow> {
    app.webview_windows()
        .into_values()
        .filter(|window| is_chat_window(window.label()))
}

#[cfg(target_os = "macos")]
pub fn any_open(app: &AppHandle) -> bool {
    all(app).next().is_some()
}

#[cfg(target_os = "macos")]
pub fn focused(app: &AppHandle) -> Option<WebviewWindow> {
    all(app).find(|window| window.is_focused().unwrap_or(false))
}

/// These pages may not listen for the shell's events, so an event is run in as a DOM one.
pub fn send(webview: &Webview, event: &str, detail: &impl serde::Serialize) {
    let sent = serde_json::to_string(detail)
        .map_err(|error| error.to_string())
        .and_then(|detail| {
            webview
                .eval(format!(
                    "window.dispatchEvent(new CustomEvent('{event}', {{ detail: {detail} }}))"
                ))
                .map_err(|error| error.to_string())
        });
    if let Err(error) = sent {
        log::warn!("Could not send {event} to {}: {error}", webview.label());
    }
}

pub fn close_all(app: &AppHandle) {
    for window in all(app) {
        let _ = window.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_numbered_labels_are_chat_windows() {
        assert!(is_chat_window("chat-1") && is_chat_window("chat-12"));
        for label in ["main", "chat-", "chat-x", "chat-1x", "unsloth-browser-1"] {
            assert!(!is_chat_window(label), "{label}");
        }
    }

    #[test]
    fn a_closed_windows_label_is_used_again() {
        assert_eq!(free_label(|_| false), "chat-1");
        assert_eq!(
            free_label(|label| ["chat-1", "chat-3"].contains(&label)),
            "chat-2"
        );
    }

    #[test]
    fn only_this_apps_chats_open_in_a_window() {
        let home = Url::parse("tauri://localhost/hub").unwrap();
        let path = |url: &str| own_chat_path(&Url::parse(url).unwrap(), &home);
        assert_eq!(
            path("tauri://localhost/chat?thread=a&project=b").as_deref(),
            Some("/chat?thread=a&project=b")
        );
        for url in [
            "https://localhost/chat?thread=a",
            "tauri://elsewhere/chat?thread=a",
            "tauri://localhost/settings",
            "tauri://localhost/chatter",
            "about:blank",
        ] {
            assert_eq!(path(url), None, "{url}");
        }
    }
}
