// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! `Unsloth.exe` and `Unsloth.app` at the top of a portable build: opens the version that
//! `app/current.txt` names. A program, because Windows and macOS do not accept a signature on a script.
//! `scripts/build_portable.py` compiles this file by itself, so it has no dependencies.

#![cfg_attr(windows, windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
fn root() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.to_path_buf())
}

#[cfg(target_os = "macos")]
fn root() -> Option<PathBuf> {
    let program = std::env::current_exe().ok()?;
    // <root>/Unsloth.app/Contents/MacOS/Unsloth
    let bundle = program.ancestors().nth(3)?;
    let bundle = original_path(bundle).unwrap_or_else(|| bundle.to_path_buf());
    Some(bundle.parent()?.to_path_buf())
}

/// macOS runs a downloaded app from a random read-only folder. This is the app's own place, or None
/// when it already runs from there.
#[cfg(target_os = "macos")]
fn original_path(bundle: &Path) -> Option<PathBuf> {
    use std::ffi::{c_char, c_int, c_void, CStr, OsStr};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr::{null, null_mut};

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFURLCreateFromFileSystemRepresentation(
            allocator: *const c_void,
            path: *const u8,
            length: isize,
            is_folder: u8,
        ) -> *const c_void;
        fn CFURLGetFileSystemRepresentation(
            url: *const c_void,
            resolve: u8,
            path: *mut u8,
            length: isize,
        ) -> u8;
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    const RTLD_LAZY: c_int = 1;
    // Not in Apple's headers, so it is looked up instead of linked.
    type OriginalPath = unsafe extern "C" fn(*const c_void, *mut *const c_void) -> *const c_void;

    let path = bundle.as_os_str().as_bytes();
    let mut found = [0u8; 4096];
    unsafe {
        let security = dlopen(
            c"/System/Library/Frameworks/Security.framework/Security".as_ptr(),
            RTLD_LAZY,
        );
        let function = dlsym(security, c"SecTranslocateCreateOriginalPathForURL".as_ptr());
        if security.is_null() || function.is_null() {
            return None;
        }
        let function: OriginalPath = std::mem::transmute(function);
        let url = CFURLCreateFromFileSystemRepresentation(
            null(),
            path.as_ptr(),
            path.len() as isize,
            1,
        );
        if url.is_null() {
            return None;
        }
        let original = function(url, null_mut());
        if original.is_null()
            || CFURLGetFileSystemRepresentation(
                original,
                1,
                found.as_mut_ptr(),
                found.len() as isize,
            ) == 0
        {
            return None;
        }
    }
    let found = CStr::from_bytes_until_nul(&found).ok()?;
    Some(PathBuf::from(OsStr::from_bytes(found.to_bytes())))
}

fn open(root: &Path) -> Result<(), String> {
    let versions = root.join("app");
    let current = versions.join("current.txt");
    let name = std::fs::read_to_string(&current)
        .map_err(|error| format!("Could not read {}: {error}", current.display()))?;
    let build = versions.join(name.trim());
    #[cfg(windows)]
    let mut command = Command::new(build.join("desktop").join("Unsloth.exe"));
    #[cfg(target_os = "macos")]
    let mut command = {
        // Read by the shell: macOS may refuse to run a downloaded script directly.
        let mut shell = Command::new("/bin/sh");
        shell.arg(build.join("launch"));
        shell
    };
    command
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .current_dir(root)
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not start {}: {error}", build.display()))
}

#[cfg(windows)]
fn show(message: &str) {
    use std::ffi::c_void;
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(
            window: *mut c_void,
            text: *const u16,
            title: *const u16,
            kind: u32,
        ) -> i32;
    }
    const MB_ICONERROR: u32 = 0x10;
    let wide = |text: &str| text.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (text, title) = (wide(message), wide("Unsloth"));
    unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), MB_ICONERROR) };
}

#[cfg(target_os = "macos")]
fn show(message: &str) {
    let script = "on run arguments\ndisplay alert \"Unsloth\" message (item 1 of arguments) as critical\nend run";
    let _ = Command::new("/usr/bin/osascript").args(["-e", script, message]).status();
}

fn main() {
    let opened = root()
        .ok_or_else(|| "Could not find the folder of Unsloth.".to_string())
        .and_then(|root| open(&root));
    if let Err(message) = opened {
        show(&message);
        std::process::exit(1);
    }
}
