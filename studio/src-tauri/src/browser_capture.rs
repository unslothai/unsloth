// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Print and screenshot for the browser panel. Native views use their own engine; everything else
//! is captured from the app's webview, cropped to the page area.

use crate::browser_webview::{
    end_capture, require_main, show_for_capture, view, BrowserViews, ViewBounds,
};
use std::sync::Mutex;
use std::time::Duration;
use tauri::ipc::Response;
use tauri::{Manager, Runtime, Webview};

const CAPTURE_TIMEOUT: Duration = Duration::from_secs(10);
const SHOW_FOR_CAPTURE_PAINT: Duration = Duration::from_millis(150);
/// Larger than any screen's worth of pixels; a bigger answer is not a screenshot.
const MAX_PNG_BYTES: usize = 64 * 1024 * 1024;

/// A rect in the calling webview's CSS pixels, plus its width in CSS pixels to scale by its zoom.
#[derive(Clone, Copy)]
struct Clip {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    viewport_width: f64,
}

type Done = Box<dyn FnOnce(Result<Vec<u8>, String>) + Send>;

#[tauri::command]
pub async fn browser_capture<R: Runtime>(
    webview: Webview<R>,
    tab_id: Option<String>,
    bounds: Option<ViewBounds>,
) -> Result<Response, String> {
    require_main(&webview)?;
    let app = webview.app_handle().clone();
    let tab = tab_id.clone();
    let (target, clip) = match (tab_id, bounds) {
        (Some(tab_id), _) => (view(webview.app_handle(), &tab_id)?, None),
        (None, Some(bounds)) => {
            let (x, y, width, height, viewport_width) = bounds.parts();
            if !(width >= 1.0 && height >= 1.0 && viewport_width >= 1.0) {
                return Err("nothing to capture".into());
            }
            let clip = Clip {
                x: x.max(0.0),
                y: y.max(0.0),
                width,
                height,
                viewport_width,
            };
            (webview, Some(clip))
        }
        (None, None) => return Err("nothing to capture".into()),
    };
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let sender = Mutex::new(Some(sender));
    let done: Done = Box::new(move |result| {
        if let Some(sender) = sender.lock().unwrap().take() {
            let _ = sender.send(result);
        }
    });
    let views = app.state::<BrowserViews>();
    let shown_for_shot = match tab.as_deref() {
        Some(tab) => show_for_capture(&views, &target, tab).await,
        None => false,
    };
    if shown_for_shot {
        // A frame for the page to paint where it now sits.
        tokio::time::sleep(SHOW_FOR_CAPTURE_PAINT).await;
    }
    let captured = target
        .with_webview(move |platform| platform_capture(platform, clip, done))
        .map_err(|error| error.to_string());
    let png = match captured {
        Ok(()) => tokio::time::timeout(CAPTURE_TIMEOUT, receiver).await,
        Err(error) => Ok(Ok(Err(error))),
    };
    if let (true, Some(tab)) = (shown_for_shot, tab.as_deref()) {
        end_capture(&views, &target, tab).await;
    }
    let png = match png {
        Ok(Ok(result)) => result?,
        _ => return Err("The screenshot didn't finish".into()),
    };
    if png.is_empty() || png.len() > MAX_PNG_BYTES {
        return Err("The screenshot came back empty".into());
    }
    Ok(Response::new(png))
}

/// Async: `with_webview` runs on the main thread, which a sync command would be holding.
#[tauri::command]
pub async fn browser_view_print<R: Runtime>(
    webview: Webview<R>,
    tab_id: String,
) -> Result<(), String> {
    require_main(&webview)?;
    let page = view(webview.app_handle(), &tab_id)?;
    let (sender, receiver) = tokio::sync::oneshot::channel();
    page.with_webview(move |platform| {
        let _ = sender.send(platform_print(platform));
    })
    .map_err(|error| error.to_string())?;
    // Only until the dialog is up.
    match tokio::time::timeout(Duration::from_secs(5), receiver).await {
        Ok(Ok(result)) => result,
        _ => Err("The print dialog didn't open".into()),
    }
}

#[cfg(target_os = "macos")]
fn platform_capture(platform: tauri::webview::PlatformWebview, clip: Option<Clip>, done: Done) {
    use block2::RcBlock;
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSBitmapImageFileType, NSBitmapImageRep, NSImage};
    use objc2_foundation::{NSDictionary, NSError, NSPoint, NSRect, NSSize};
    use objc2_web_kit::{WKSnapshotConfiguration, WKWebView};

    let Some(mtm) = MainThreadMarker::new() else {
        return done(Err("Not on the main thread".into()));
    };
    // Safety: wry's live view, used on the main thread.
    unsafe {
        let view = &*(platform.inner() as *const WKWebView);
        let config = WKSnapshotConfiguration::new(mtm);
        if let Some(clip) = clip {
            // WKWebView is flipped, so its points read like CSS pixels, scaled by the app's zoom.
            let width = view.frame().size.width;
            let scale = if width > 0.0 { width / clip.viewport_width } else { 1.0 };
            config.setRect(NSRect::new(
                NSPoint::new(clip.x * scale, clip.y * scale),
                NSSize::new(clip.width * scale, clip.height * scale),
            ));
        }
        let done = Mutex::new(Some(done));
        let handler = RcBlock::new(move |image: *mut NSImage, _error: *mut NSError| {
            let Some(done) = done.lock().unwrap().take() else {
                return;
            };
            let png = image
                .as_ref()
                .and_then(|image| image.TIFFRepresentation())
                .and_then(|tiff| NSBitmapImageRep::imageRepWithData(&tiff))
                .and_then(|bitmap| {
                    bitmap.representationUsingType_properties(
                        NSBitmapImageFileType::PNG,
                        &NSDictionary::new(),
                    )
                })
                .map(|data| data.to_vec());
            done(png.ok_or_else(|| "The page couldn't be captured".to_string()));
        });
        view.takeSnapshotWithConfiguration_completionHandler(Some(&config), &handler);
    }
}

#[cfg(windows)]
fn platform_capture(platform: tauri::webview::PlatformWebview, clip: Option<Clip>, done: Done) {
    use base64::Engine;
    use webview2_com::CallDevToolsProtocolMethodCompletedHandler;
    use windows_core::HSTRING;

    let mut params = serde_json::json!({ "format": "png", "fromSurface": true });
    if let Some(clip) = clip {
        // The protocol clips in the view's own pixels, which the app's zoom scales away from CSS pixels.
        let mut zoom = 1.0;
        let _ = unsafe { platform.controller().ZoomFactor(&mut zoom) };
        params["clip"] = serde_json::json!({
            "x": clip.x * zoom,
            "y": clip.y * zoom,
            "width": clip.width * zoom,
            "height": clip.height * zoom,
            "scale": 1,
        });
    }
    let done = std::sync::Arc::new(Mutex::new(Some(done)));
    let finish = {
        let done = done.clone();
        move |result: Result<Vec<u8>, String>| {
            if let Some(done) = done.lock().unwrap().take() {
                done(result);
            }
        }
    };
    let answer = finish.clone();
    let handler = CallDevToolsProtocolMethodCompletedHandler::create(Box::new(
        move |result, json: String| {
            answer(
                result
                    .map_err(|error| error.to_string())
                    .and_then(|()| {
                        let value: serde_json::Value =
                            serde_json::from_str(&json).map_err(|error| error.to_string())?;
                        let data = value
                            .get("data")
                            .and_then(|data| data.as_str())
                            .ok_or("The page couldn't be captured")?;
                        base64::engine::general_purpose::STANDARD
                            .decode(data)
                            .map_err(|error| error.to_string())
                    }),
            );
            Ok(())
        },
    ));
    // Bound, not inlined: the call reads both strings while it runs.
    let method = HSTRING::from("Page.captureScreenshot");
    let params = HSTRING::from(params.to_string());
    let started = unsafe {
        platform
            .controller()
            .CoreWebView2()
            .and_then(|webview| webview.CallDevToolsProtocolMethod(&method, &params, &handler))
    };
    if let Err(error) = started {
        finish(Err(error.to_string()));
    }
}

/// Capture the native page, or crop the app's snapshot for non-native panel content.
#[cfg(target_os = "linux")]
fn platform_capture(platform: tauri::webview::PlatformWebview, clip: Option<Clip>, done: Done) {
    use webkit2gtk::{SnapshotOptions, SnapshotRegion, WebViewExt};

    let view = platform.inner();
    let clip = clip.map(|clip| {
        use gtk::prelude::WidgetExt;
        // The page rounds its width down, which at some zooms puts the crop's far edges past the snapshot.
        let viewport_width = f64::from(view.allocated_width()) / view.zoom_level();
        Clip { viewport_width, ..clip }
    });
    view.snapshot(
        SnapshotRegion::Visible,
        SnapshotOptions::NONE,
        None::<&webkit2gtk::gio::Cancellable>,
        move |result| {
            done(
                result
                    .map_err(|error| error.to_string())
                    .and_then(|surface| match clip {
                        Some(clip) => crop_png(&surface, clip),
                        None => {
                            let mut png = Vec::new();
                            surface.write_to_png(&mut png).map_err(|error| error.to_string())?;
                            Ok(png)
                        }
                    }),
            )
        },
    );
}

#[cfg(target_os = "linux")]
fn crop_png(source: &gtk::cairo::Surface, clip: Clip) -> Result<Vec<u8>, String> {
    use gtk::cairo::{Context, Format, ImageSurface};

    let source = ImageSurface::try_from(source.clone())
        .map_err(|_| "The page couldn't be captured".to_string())?;
    // WebKitGTK hands back device pixels with no device scale set, so measure the snapshot itself.
    source.set_device_scale(1.0, 1.0);
    let scale = f64::from(source.width()) / clip.viewport_width;
    let edge = |css: f64| (css * scale).round();
    let (x, y) = (edge(clip.x), edge(clip.y));
    let out = ImageSurface::create(
        Format::ARgb32,
        (edge(clip.x + clip.width) - x).max(1.0) as i32,
        (edge(clip.y + clip.height) - y).max(1.0) as i32,
    )
    .map_err(|error| error.to_string())?;
    {
        let context = Context::new(&out).map_err(|error| error.to_string())?;
        context
            .set_source_surface(&source, -x, -y)
            .map_err(|error| error.to_string())?;
        context.paint().map_err(|error| error.to_string())?;
    }
    let mut png = Vec::new();
    out.write_to_png(&mut png)
        .map_err(|error| error.to_string())?;
    Ok(png)
}

#[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
fn platform_capture(_platform: tauri::webview::PlatformWebview, _clip: Option<Clip>, done: Done) {
    done(Err("Screenshots aren't supported here".into()));
}

/// Not wry's `print()`, which zeroes margins on the app's shared print info.
#[cfg(target_os = "macos")]
fn platform_print(platform: tauri::webview::PlatformWebview) -> Result<(), String> {
    use objc2::MainThreadMarker;
    use objc2_app_kit::NSPrintInfo;
    use objc2_foundation::NSCopying;
    use objc2_web_kit::WKWebView;

    if MainThreadMarker::new().is_none() {
        return Err("Not on the main thread".into());
    }
    // Safety: wry's live view, used on the main thread.
    unsafe {
        let view = &*(platform.inner() as *const WKWebView);
        let window = view.window().ok_or("The page isn't in a window")?;
        let operation = view.printOperationWithPrintInfo(&NSPrintInfo::sharedPrintInfo().copy());
        operation.setShowsPrintPanel(true);
        operation.setShowsProgressPanel(true);
        if let Some(title) = view.title().filter(|title| title.length() > 0) {
            operation.setJobTitle(Some(&title));
        }
        operation.runOperationModalForWindow_delegate_didRunSelector_contextInfo(
            &window,
            None,
            None,
            std::ptr::null_mut(),
        );
    }
    Ok(())
}

/// Not `window.print()`, which the page can replace.
#[cfg(windows)]
fn platform_print(platform: tauri::webview::PlatformWebview) -> Result<(), String> {
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2_16, COREWEBVIEW2_PRINT_DIALOG_KIND_BROWSER,
    };
    use windows_core::Interface;
    unsafe {
        platform
            .controller()
            .CoreWebView2()
            .and_then(|webview| webview.cast::<ICoreWebView2_16>())
            .and_then(|webview| webview.ShowPrintUI(COREWEBVIEW2_PRINT_DIALOG_KIND_BROWSER))
            .map_err(|error| error.to_string())
    }
}

#[cfg(target_os = "linux")]
fn platform_print(platform: tauri::webview::PlatformWebview) -> Result<(), String> {
    use gtk::prelude::*;
    use webkit2gtk::{PrintOperation, PrintOperationExt};
    let view = platform.inner();
    let parent = view.toplevel().and_then(|widget| widget.downcast::<gtk::Window>().ok());
    // The GTK dialog blocks until dismissed; acknowledge before entering its nested loop.
    glib::idle_add_local_once(move || {
        PrintOperation::new(&view).run_dialog(parent.as_ref());
    });
    Ok(())
}

#[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
fn platform_print(_platform: tauri::webview::PlatformWebview) -> Result<(), String> {
    Err("No native pages here".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_bounds_match_the_panel() {
        // Matches the bounds capture.ts sends: the page area rect and viewport width, in CSS pixels.
        let bounds: ViewBounds = serde_json::from_value(serde_json::json!({
            "x": 640.5, "y": 96, "width": 579, "height": 799, "viewportWidth": 1440
        }))
        .unwrap();
        assert_eq!(bounds.parts(), (640.5, 96.0, 579.0, 799.0, 1440.0));
    }

    #[cfg(target_os = "linux")]
    fn panel_crop(device: i32, zoom: f64) -> gtk::cairo::ImageSurface {
        use gtk::cairo::{Context, Format, ImageSurface};

        let (window, panel) = ((1440.0, 900.0), (1060.0, 80.0, 380.0, 820.0));
        let pixels = f64::from(device) * zoom;
        let snapshot = ImageSurface::create(
            Format::Rgb24,
            (window.0 * pixels) as i32,
            (window.1 * pixels) as i32,
        )
        .unwrap();
        {
            let context = Context::new(&snapshot).unwrap();
            context.set_source_rgb(0.0, 1.0, 0.0);
            context.paint().unwrap();
            context.set_source_rgb(1.0, 0.0, 1.0);
            context.rectangle(panel.0 * pixels, panel.1 * pixels, panel.2 * pixels, panel.3 * pixels);
            context.fill().unwrap();
        }
        let clip = Clip {
            x: panel.0,
            y: panel.1,
            width: panel.2,
            height: panel.3,
            viewport_width: window.0,
        };
        let png = crop_png(&snapshot, clip).unwrap();
        let shot = ImageSurface::create_from_png(&mut png.as_slice()).unwrap();
        assert_eq!(
            (shot.width(), shot.height()),
            ((panel.2 * pixels) as i32, (panel.3 * pixels) as i32)
        );
        shot
    }

    #[cfg(target_os = "linux")]
    fn only_magenta(mut shot: gtk::cairo::ImageSurface) -> bool {
        let data = shot.data().unwrap();
        data.chunks_exact(4)
            .all(|pixel| u32::from_ne_bytes(pixel.try_into().unwrap()) & 0xFF_FFFF == 0xFF_00FF)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_panel_crop_is_the_panel_at_every_display_scale_and_zoom() {
        for (device, zoom) in [(1, 1.0), (2, 1.0), (3, 1.0), (1, 1.25), (2, 0.75)] {
            assert!(only_magenta(panel_crop(device, zoom)), "scale {device}, zoom {zoom}");
        }
    }
}
