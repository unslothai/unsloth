// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

/// Call before spawning children or library-loading threads.
#[cfg(windows)]
pub fn turn_off() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        GetErrorMode, SetErrorMode, SEM_FAILCRITICALERRORS,
    };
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
