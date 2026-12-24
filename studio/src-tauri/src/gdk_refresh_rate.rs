// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! WebKitGTK divides by its monitor's refresh rate (DisplayLinkGLib.cpp; fixed on WebKit main by
//! d60e429d5e, in no 2.54 release). GDK reports 0 while an output has no mode, as when a Wayland
//! session loses and regains its displays, and the app died with SIGFPE (#24840).
//! The dynamic linker prefers the executable's symbol, so WebKit's call lands here.

use std::os::raw::c_int;
use std::sync::OnceLock;

type RefreshRate = unsafe extern "C" fn(*mut gdk::ffi::GdkMonitor) -> c_int;

const DEFAULT_MILLIHERTZ: c_int = 60_000;

/// WebKit divides by whole hertz, so anything under 1 Hz is zero to it.
fn usable_rate(millihertz: c_int) -> c_int {
    if millihertz < 1_000 {
        DEFAULT_MILLIHERTZ
    } else {
        millihertz
    }
}

fn gdk_refresh_rate() -> Option<RefreshRate> {
    static REAL: OnceLock<Option<RefreshRate>> = OnceLock::new();
    *REAL.get_or_init(|| unsafe {
        let symbol = libc::dlsym(libc::RTLD_NEXT, c"gdk_monitor_get_refresh_rate".as_ptr());
        (!symbol.is_null()).then(|| std::mem::transmute::<*mut libc::c_void, RefreshRate>(symbol))
    })
}

/// # Safety
/// `monitor` must be a live `GdkMonitor`, as for GDK's own function.
#[no_mangle]
pub unsafe extern "C" fn gdk_monitor_get_refresh_rate(monitor: *mut gdk::ffi::GdkMonitor) -> c_int {
    usable_rate(gdk_refresh_rate().map_or(0, |real| unsafe { real(monitor) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_rates_webkit_would_round_to_zero_change() {
        for rate in [c_int::MIN, -1, 0, 1, 999] {
            assert_eq!(usable_rate(rate), 60_000);
        }
        for rate in [1_000, 23_976, 59_940, 60_000, 143_998, 360_000, c_int::MAX] {
            assert_eq!(usable_rate(rate), rate);
        }
    }

    /// Without the export WebKit would silently keep calling GDK's function.
    #[test]
    fn libraries_resolve_to_this_executable() {
        let resolved =
            unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"gdk_monitor_get_refresh_rate".as_ptr()) };
        assert_eq!(
            resolved as usize,
            gdk_monitor_get_refresh_rate as RefreshRate as usize
        );
        let real = gdk_refresh_rate().expect("GDK is linked");
        assert_ne!(real as usize, resolved as usize);
    }
}
