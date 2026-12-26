// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

//! Call before any other Xlib call: without XInitThreads, GDK may exit silently.

#[cfg(target_os = "linux")]
mod imp {
    use std::os::raw::{c_char, c_int, c_void};

    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

    /// dlsym: libX11 may be absent.
    pub fn init() -> bool {
        let symbol = unsafe { dlsym(RTLD_DEFAULT, c"XInitThreads".as_ptr()) };
        if symbol.is_null() {
            return false;
        }
        let init_threads: extern "C" fn() -> c_int = unsafe { std::mem::transmute(symbol) };
        init_threads() != 0
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub fn init() -> bool {
        false
    }
}

pub fn init_x11_threads() -> bool {
    imp::init()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_is_safe_to_call_and_idempotent() {
        let first = init_x11_threads();
        assert_eq!(first, init_x11_threads());
    }
}
