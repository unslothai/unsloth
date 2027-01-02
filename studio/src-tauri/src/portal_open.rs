// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Linux only: opens a web link through the XDG desktop portal when the opener plugin's launchers fail.
//! In a distrobox, `xdg-open` runs the host's copy through host-spawn without
//! DISPLAY/WAYLAND_DISPLAY, so it only tries terminal browsers and exits 3. The portal is
//! reached over the session bus the container shares with the host, and opens the host's browser.

/// Same schemes the `opener:allow-open-url` capability allows.
fn checked_web_url(url: &str) -> Result<String, String> {
    let parsed = tauri::Url::parse(url.trim()).map_err(|_| format!("Not a web link: {url}"))?;
    match parsed.scheme() {
        "http" | "https" | "mailto" => Ok(parsed.into()),
        _ => Err(format!("Not a web link: {url}")),
    }
}

/// Where the portal puts the request for `handle_token`, so its `Response` can be watched
/// before the call returns.
fn request_path(unique_name: &str, token: &str) -> String {
    let sender = unique_name.trim_start_matches(':').replace('.', "_");
    format!("/org/freedesktop/portal/desktop/request/{sender}/{token}")
}

#[tauri::command]
pub async fn open_url_portal(url: String) -> Result<(), String> {
    let url = checked_web_url(&url)?;
    tauri::async_runtime::spawn_blocking(move || platform::open_uri(&url))
        .await
        .map_err(|error| error.to_string())?
}

mod platform {
    use gio::prelude::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    const PORTAL: &str = "org.freedesktop.portal.Desktop";
    const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
    const CALL_TIMEOUT_MS: i32 = 10_000;
    /// The portal answers once the handler is launched, or once a chooser it showed is closed.
    /// No answer by then is reported as not opened, so callers keep what they offered.
    const RESPONSE_WAIT: Duration = Duration::from_secs(60);

    static NEXT_TOKEN: AtomicU32 = AtomicU32::new(0);

    pub fn open_uri(url: &str) -> Result<(), String> {
        let context = glib::MainContext::new();
        context
            .with_thread_default(|| open_uri_on(&context, url))
            .map_err(|error| error.to_string())?
    }

    fn open_uri_on(context: &glib::MainContext, url: &str) -> Result<(), String> {
        let bus = gio::bus_get_sync(gio::BusType::Session, gio::Cancellable::NONE)
            .map_err(|error| format!("Desktop portal: no session bus ({error})"))?;
        let unique_name = bus
            .unique_name()
            .ok_or("Desktop portal: the session bus gave no name")?;
        let token = format!(
            "unsloth_{}_{}",
            std::process::id(),
            NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)
        );
        let expected = super::request_path(&unique_name, &token);

        // Every Response the portal sends is kept by path, so one sent to a portal-chosen
        // handle before OpenURI returns (portals that ignore handle_token) is not lost.
        let responses = Rc::new(RefCell::new(Vec::<(String, Option<u32>)>::new()));
        let subscription = watch_responses(&bus, &responses);

        let options = glib::VariantDict::new(None);
        options.insert("handle_token", token.as_str());
        let args =
            glib::Variant::tuple_from_iter(["".to_variant(), url.to_variant(), options.end()]);
        let reply = bus.call_sync(
            Some(PORTAL),
            PORTAL_PATH,
            "org.freedesktop.portal.OpenURI",
            "OpenURI",
            Some(&args),
            Some(glib::VariantTy::new("(o)").expect("valid variant type")),
            gio::DBusCallFlags::NONE,
            CALL_TIMEOUT_MS,
            gio::Cancellable::NONE,
        );
        let outcome = match reply {
            Err(error) => Err(format!("Desktop portal: {error}")),
            Ok(reply) => {
                let handle = reply
                    .child_value(0)
                    .str()
                    .map(str::to_owned)
                    .unwrap_or(expected);
                wait_for_response(context, &responses, &handle)
            }
        };
        bus.signal_unsubscribe(subscription);
        outcome
    }

    fn watch_responses(
        bus: &gio::DBusConnection,
        responses: &Rc<RefCell<Vec<(String, Option<u32>)>>>,
    ) -> gio::SignalSubscriptionId {
        let seen = responses.clone();
        bus.signal_subscribe(
            Some(PORTAL),
            Some("org.freedesktop.portal.Request"),
            Some("Response"),
            None,
            None,
            gio::DBusSignalFlags::NONE,
            move |_, _, path, _, _, params| {
                seen.borrow_mut()
                    .push((path.to_owned(), params.child_value(0).get::<u32>()))
            },
        )
    }

    fn wait_for_response(
        context: &glib::MainContext,
        responses: &RefCell<Vec<(String, Option<u32>)>>,
        handle: &str,
    ) -> Result<(), String> {
        let deadline = Instant::now() + RESPONSE_WAIT;
        let answer = loop {
            let found = responses
                .borrow()
                .iter()
                .find(|(path, _)| path == handle)
                .map(|(_, code)| *code);
            if let Some(code) = found {
                break code;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("Desktop portal did not confirm that the link opened".to_string());
            }
            let wake = glib::timeout_source_new(left, None, glib::Priority::DEFAULT, || {
                glib::ControlFlow::Break
            });
            wake.attach(Some(context));
            context.iteration(true);
            wake.destroy();
        };
        match answer {
            Some(0) => Ok(()),
            // Not opened either: callers keep what they offered (the update card) instead of dismissing it.
            Some(1) => Err(
                "Desktop portal: the app chooser was closed without opening the link".to_string(),
            ),
            _ => Err("Desktop portal could not open the link".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_web_links_reach_the_portal() {
        assert_eq!(
            checked_web_url(" https://github.com/unslothai/unsloth/releases/tag/v1.0.0 ").unwrap(),
            "https://github.com/unslothai/unsloth/releases/tag/v1.0.0"
        );
        assert!(checked_web_url("mailto:support@unsloth.ai").is_ok());
        for refused in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "/tmp/x",
            "smb://host/share",
        ] {
            assert!(checked_web_url(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn request_path_follows_the_portal_convention() {
        assert_eq!(
            request_path(":1.224", "unsloth_7_0"),
            "/org/freedesktop/portal/desktop/request/1_224/unsloth_7_0"
        );
    }
}
