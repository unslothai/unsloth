// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Read at launch: WebView2 only takes the language as a browser argument (`--lang`).
//! WKWebView has no such switch, so macOS keeps its per-field context menu.

use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use tauri::Manager;

const SETTING_FILE: &str = "spellcheck-language-v1";

pub const PLATFORM_CONFIGURABLE: bool = cfg!(any(target_os = "windows", target_os = "linux"));

/// `en` or `en-US` only, so nothing else ever reaches a browser argument.
fn valid(tag: &str) -> bool {
    let (language, region) = tag.split_once('-').unwrap_or((tag, "AA"));
    (2..=3).contains(&language.len())
        && language.bytes().all(|b| b.is_ascii_lowercase())
        && region.len() == 2
        && region.bytes().all(|b| b.is_ascii_uppercase())
}

fn read_setting(config_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(config_dir.join(SETTING_FILE)).ok()?;
    Some(text.trim().to_string()).filter(|tag| valid(tag))
}

pub fn launch_setting(config_dir: Option<&Path>) -> Option<String> {
    config_dir
        .filter(|_| PLATFORM_CONFIGURABLE)
        .and_then(read_setting)
}

fn write_setting(config_dir: &Path, language: Option<&str>) -> std::io::Result<()> {
    let path = config_dir.join(SETTING_FILE);
    match language {
        Some(tag) => crate::gpu_rendering::write_atomically(&path, format!("{tag}\n").as_bytes()),
        None => match fs::remove_file(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        },
    }
}

/// Explicit args replace wry's WebView2 defaults, so the defaults are repeated when there are none.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn with_windows_lang(args: Option<String>, language: Option<&str>) -> Option<String> {
    let Some(language) = language else {
        return args;
    };
    let base = args.unwrap_or_else(|| crate::gpu_rendering::WEBVIEW2_DEFAULT_ARGS.to_string());
    Some(format!("{base} --lang={language}"))
}

/// enchant names (`en_US`); empty is the locale's dictionary.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn webkit_languages(language: Option<&str>) -> Vec<String> {
    language
        .map(|tag| tag.replace('-', "_"))
        .into_iter()
        .collect()
}

pub struct LaunchState {
    pub language: Option<String>,
    /// False on macOS and in a bundled AppImage, whose WebKit spell checker stays off.
    pub configurable: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpellCheckLanguageStatus {
    language: Option<String>,
    configurable: bool,
    restart_required: bool,
    /// `--lang` also replaces `navigator.languages`; the frontend keeps Auto settings on these.
    system_languages: Vec<String>,
}

fn status(launch: &LaunchState, language: Option<String>) -> SpellCheckLanguageStatus {
    SpellCheckLanguageStatus {
        restart_required: language != launch.language,
        language,
        configurable: launch.configurable,
        system_languages: system_languages(),
    }
}

#[cfg(windows)]
fn system_languages() -> Vec<String> {
    use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};

    let (mut count, mut len) = (0u32, 0u32);
    // SAFETY: a null buffer asks only for the length, which sizes the second call.
    let sized = unsafe {
        GetUserPreferredUILanguages(
            MUI_LANGUAGE_NAME,
            &mut count,
            std::ptr::null_mut(),
            &mut len,
        )
    };
    let mut buffer = vec![0u16; len as usize];
    // SAFETY: the buffer holds the `len` UTF-16 units the first call asked for.
    if sized == 0
        || unsafe {
            GetUserPreferredUILanguages(
                MUI_LANGUAGE_NAME,
                &mut count,
                buffer.as_mut_ptr(),
                &mut len,
            )
        } == 0
    {
        return Vec::new();
    }
    buffer
        .split(|&unit| unit == 0)
        .filter(|name| !name.is_empty())
        .map(String::from_utf16_lossy)
        .collect()
}

#[cfg(not(windows))]
fn system_languages() -> Vec<String> {
    Vec::new()
}

fn config_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_config_dir()
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub fn get_spellcheck_language(
    app: tauri::AppHandle,
    launch: tauri::State<'_, LaunchState>,
) -> Result<SpellCheckLanguageStatus, String> {
    let stored = if launch.configurable {
        read_setting(&config_dir(&app)?)
    } else {
        None
    };
    Ok(status(&launch, stored))
}

/// None goes back to the system language.
#[tauri::command]
pub fn set_spellcheck_language(
    app: tauri::AppHandle,
    launch: tauri::State<'_, LaunchState>,
    language: Option<String>,
) -> Result<SpellCheckLanguageStatus, String> {
    if !launch.configurable || language.as_deref().is_some_and(|tag| !valid(tag)) {
        return Err(format!("Cannot set spell check language {language:?}"));
    }
    write_setting(&config_dir(&app)?, language.as_deref()).map_err(|error| error.to_string())?;
    Ok(status(&launch, language))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_language_and_region_tags_are_accepted() {
        for tag in ["en", "fil", "en-US", "pt-BR"] {
            assert!(valid(tag), "{tag}");
        }
        for tag in [
            "",
            "e",
            "EN",
            "en-us",
            "en_US",
            "es-419",
            "en-US --disable-gpu",
            "--lang=en",
        ] {
            assert!(!valid(tag), "{tag}");
        }
    }

    #[test]
    fn the_setting_round_trips_and_bad_files_read_as_the_system_language() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_setting(dir.path()), None);
        write_setting(dir.path(), Some("de-DE")).unwrap();
        assert_eq!(read_setting(dir.path()).as_deref(), Some("de-DE"));
        write_setting(dir.path(), None).unwrap();
        write_setting(dir.path(), None).unwrap();
        assert_eq!(read_setting(dir.path()), None);
        fs::write(dir.path().join(SETTING_FILE), "en-US --disable-gpu").unwrap();
        assert_eq!(read_setting(dir.path()), None);
    }

    #[test]
    fn the_windows_arguments_keep_wrys_defaults_and_the_gpu_switch() {
        use crate::gpu_rendering::{
            windows_main_browser_args, GpuRendering, WEBVIEW2_DEFAULT_ARGS,
        };
        assert_eq!(with_windows_lang(None, None), None);
        assert_eq!(
            with_windows_lang(None, Some("en-US")).unwrap(),
            format!("{WEBVIEW2_DEFAULT_ARGS} --lang=en-US")
        );
        let off = windows_main_browser_args(GpuRendering::Off);
        let both = with_windows_lang(off.clone(), Some("de-DE")).unwrap();
        assert_eq!(both, format!("{} --lang=de-DE", off.unwrap()));
        assert_eq!(webkit_languages(Some("en-US")), ["en_US"]);
        assert!(webkit_languages(None).is_empty());
    }

    #[test]
    fn a_change_waits_for_the_restart_and_windows_reports_its_languages() {
        let launch = LaunchState {
            language: None,
            configurable: true,
        };
        assert!(!status(&launch, None).restart_required);
        let changed = serde_json::to_value(status(&launch, Some("en-US".into()))).unwrap();
        assert_eq!(changed["restartRequired"], true);
        assert_eq!(
            changed["systemLanguages"].as_array().unwrap().is_empty(),
            !cfg!(windows)
        );
    }
}
