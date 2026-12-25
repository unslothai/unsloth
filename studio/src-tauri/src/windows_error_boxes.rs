// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

//! A library Windows refuses (Smart App Control) or cannot read makes the loader open a "Bad Image" box
//! over the app. The error mode is inherited, so one call here covers every process the app starts: the
//! installer, the update, the preflight checks and the backend, including a Studio too old to do it itself.

/// Call before the first child process and before any thread that could load a library.
#[cfg(windows)]
pub fn turn_off() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        GetErrorMode, SetErrorMode, SEM_FAILCRITICALERRORS,
    };
    // Keep what the app inherited; only add the flag.
    unsafe { SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS) };
}

#[cfg(all(test, windows))]
mod tests {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        GetErrorMode, SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOOPENFILEERRORBOX,
    };

    #[test]
    fn adds_the_flag_and_keeps_the_inherited_ones() {
        let before = unsafe { SetErrorMode(SEM_NOOPENFILEERRORBOX) };
        super::turn_off();
        super::turn_off();
        let mode = unsafe { GetErrorMode() };
        unsafe { SetErrorMode(before) };
        assert_eq!(mode, SEM_NOOPENFILEERRORBOX | SEM_FAILCRITICALERRORS);
    }
}
