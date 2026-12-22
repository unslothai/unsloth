// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! macOS: tell the panel when a tab's load ends without a page. WebKit has no error page and wry no
//! callback for it, so an unreachable site stayed blank, loading.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use objc2::{
    runtime::{AnyObject, Imp, Sel},
    sel,
};
use objc2_foundation::{ns_string, NSError, NSString, NSURL};
use objc2_web_kit::{WKNavigation, WKWebView};
use tauri::{Manager, Runtime, Webview};

use crate::browser_context_downloads::add_callbacks;
use crate::browser_webview::{load_failed, load_stopped};

type Report = Rc<dyn Fn(Outcome)>;
type Callback = unsafe extern "C-unwind" fn(
    *mut AnyObject,
    Sel,
    *mut WKWebView,
    *mut WKNavigation,
    *mut NSError,
);

thread_local! {
    /// Tab views by WKWebView address.
    static VIEWS: RefCell<HashMap<usize, Report>> = RefCell::new(HashMap::new());
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Stopped,
    Failed { url: String, message: String },
}

pub(crate) fn watch<R: Runtime>(webview: &Webview<R>) {
    let app = webview.app_handle().clone();
    let label = webview.label().to_string();
    let _ = webview.with_webview(move |platform| {
        // Safety: wry's live view, on the main thread.
        let Some(view) = (unsafe { (platform.inner() as *const WKWebView).as_ref() }) else {
            return;
        };
        add_callbacks(
            view,
            &[
                (
                    sel!(webView:didFailProvisionalNavigation:withError:),
                    callback(did_fail_provisional),
                    c"v@:@@@",
                ),
                (
                    sel!(webView:didFailNavigation:withError:),
                    callback(did_fail),
                    c"v@:@@@",
                ),
            ],
        );
        let report: Report = Rc::new(move |outcome| {
            let Some(page) = app.get_webview(&label) else {
                return;
            };
            match outcome {
                Outcome::Stopped => load_stopped(&page),
                Outcome::Failed { url, message } => load_failed(&page, url, message),
            }
        });
        VIEWS.with(|views| views.borrow_mut().insert(key(view), report));
    });
}

pub(crate) fn forget<R: Runtime>(webview: &Webview<R>) {
    let _ = webview.with_webview(|platform| {
        let view = platform.inner() as usize;
        VIEWS.with(|views| views.borrow_mut().remove(&view));
    });
}

fn key(view: &WKWebView) -> usize {
    view as *const WKWebView as usize
}

fn callback(callback: Callback) -> Imp {
    // Safety: matches "v@:@@@".
    unsafe { std::mem::transmute::<Callback, Imp>(callback) }
}

unsafe extern "C-unwind" fn did_fail_provisional(
    _this: *mut AnyObject,
    _cmd: Sel,
    view: *mut WKWebView,
    _navigation: *mut WKNavigation,
    error: *mut NSError,
) {
    // Safety: WebKit passes live objects on the main thread.
    unsafe { ended(view, error, false) };
}

unsafe extern "C-unwind" fn did_fail(
    _this: *mut AnyObject,
    _cmd: Sel,
    view: *mut WKWebView,
    _navigation: *mut WKNavigation,
    error: *mut NSError,
) {
    // Safety: as above.
    unsafe { ended(view, error, true) };
}

unsafe fn ended(view: *mut WKWebView, error: *mut NSError, shown: bool) {
    let (Some(view), Some(error)) = (unsafe { view.as_ref() }, unsafe { error.as_ref() }) else {
        return;
    };
    let Some(report) = VIEWS.with(|views| views.borrow().get(&key(view)).cloned()) else {
        return;
    };
    let (domain, code) = (error.domain().to_string(), error.code());
    // Another load took over.
    if unsafe { view.isLoading() } {
        return;
    }
    report(match failing_url(error) {
        Some(url) if !shown && is_failure(&domain, code) => Outcome::Failed {
            url,
            message: error.localizedDescription().to_string(),
        },
        _ => Outcome::Stopped,
    });
}

fn is_failure(domain: &str, code: isize) -> bool {
    !matches!(
        (domain, code),
        // Cancelled; interrupted by a policy (a download, or refused); left to a plug-in.
        ("NSURLErrorDomain", -999) | ("WebKitErrorDomain", 102 | 204)
    )
}

fn failing_url(error: &NSError) -> Option<String> {
    let info = error.userInfo();
    let url = info.objectForKey(ns_string!("NSErrorFailingURLKey"))?;
    match url.downcast::<NSURL>() {
        Ok(url) => url.absoluteString().map(|url| url.to_string()),
        Err(other) => other.downcast::<NSString>().ok().map(|url| url.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopped_loads_and_downloads_are_not_failures() {
        for (domain, code) in [
            ("NSURLErrorDomain", -999),
            ("WebKitErrorDomain", 102),
            ("WebKitErrorDomain", 204),
        ] {
            assert!(!is_failure(domain, code), "{domain} {code}");
        }
        // Offline, no such host, refused, bad certificate, blocked by a content rule.
        for (domain, code) in [
            ("NSURLErrorDomain", -1009),
            ("NSURLErrorDomain", -1003),
            ("NSURLErrorDomain", -1004),
            ("NSURLErrorDomain", -1202),
            ("WebKitErrorDomain", 104),
        ] {
            assert!(is_failure(domain, code), "{domain} {code}");
        }
    }
}
