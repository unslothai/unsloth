// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! The "Spell check language" desktop setting. Without it the web view checks spelling in the
//! system language, which is often not the language people write to their models in.
//!
//! WebView2 only takes the language as a browser argument (`--lang`), so on Windows a change
//! applies on the next launch. WebKitGTK takes it at any time, so Linux applies it right away.
//! WKWebView has no such switch; macOS picks the language per field from the context menu.

use log::{info, warn};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use tauri::Manager;

const SETTING_FILE: &str = "spellcheck-language-v1";

/// Windows and Linux can change it; macOS has no public switch.
pub const PLATFORM_CONFIGURABLE: bool = cfg!(any(target_os = "windows", target_os = "linux"));

/// A language tag such as `en`, `en-US` or `pt-BR`, in the casing Chromium and enchant expect.
/// Anything else is rejected, so nothing but a tag ever reaches a browser argument.
pub fn normalize(text: &str) -> Option<String> {
    let text = text.trim().replace('_', "-");
    if text.is_empty() || text.len() > 15 {
        return None;
    }
    let mut parts = text.split('-');
    let language = parts.next()?;
    if !(2..=3).contains(&language.len()) || !language.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let mut tag = language.to_ascii_lowercase();
    for part in parts {
        if part.is_empty() || part.len() > 8 || !part.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        tag.push('-');
        // Regions are written upper case (en-US), scripts title case (zh-Hant).
        if part.len() == 2 && part.bytes().all(|b| b.is_ascii_alphabetic()) {
            tag.push_str(&part.to_ascii_uppercase());
        } else if part.len() == 4 && part.bytes().all(|b| b.is_ascii_alphabetic()) {
            tag.push_str(&part[..1].to_ascii_uppercase());
            tag.push_str(&part[1..].to_ascii_lowercase());
        } else {
            tag.push_str(&part.to_ascii_lowercase());
        }
    }
    Some(tag)
}

fn setting_path(config_dir: &Path) -> PathBuf {
    config_dir.join(SETTING_FILE)
}

/// None is the system language: a missing, empty, unreadable or invalid file.
pub fn read_setting(config_dir: &Path) -> Option<String> {
    let path = setting_path(config_dir);
    match fs::read_to_string(&path) {
        Ok(text) if text.trim().is_empty() => None,
        Ok(text) => {
            let tag = normalize(&text);
            if tag.is_none() {
                warn!("Ignoring invalid spell check language {}", path.display());
            }
            tag
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            warn!(
                "Could not read spell check language {}: {error}",
                path.display()
            );
            None
        }
    }
}

/// The language the next launch applies; macOS has nothing to apply.
pub fn launch_setting(config_dir: Option<&Path>) -> Option<String> {
    match config_dir {
        Some(dir) if PLATFORM_CONFIGURABLE => read_setting(dir),
        _ => None,
    }
}

/// None (the system language) removes the file.
pub fn write_setting(config_dir: &Path, language: Option<&str>) -> Result<(), String> {
    let path = setting_path(config_dir);
    let result = match language {
        Some(tag) => crate::gpu_rendering::write_atomically(&path, format!("{tag}\n").as_bytes()),
        None => match fs::remove_file(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        },
    };
    result.map_err(|error| {
        format!(
            "Failed to save spell check language {}: {error}",
            path.display()
        )
    })
}

/// Adds `--lang` to the main window's WebView2 arguments. Any explicit value replaces wry's
/// defaults, so they are repeated when nothing else set the arguments.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn with_windows_lang(args: Option<String>, language: Option<&str>) -> Option<String> {
    let Some(language) = language else {
        return args;
    };
    let base = args.unwrap_or_else(|| crate::gpu_rendering::WEBVIEW2_DEFAULT_ARGS.to_string());
    Some(format!("{base} --lang={language}"))
}

/// What WebKitGTK (enchant) expects: `en_US`, or an empty list for the locale's dictionary.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn webkit_languages(language: Option<&str>) -> Vec<String> {
    language
        .map(|tag| vec![tag.replace('-', "_")])
        .unwrap_or_default()
}

/// What this launch applied, so the UI can tell a pending change from the running one.
pub struct LaunchState {
    pub language: Option<String>,
    /// False where the web view does no spell checking of its own (macOS, a bundled AppImage).
    pub configurable: bool,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpellCheckLanguageStatus {
    /// None is the system language.
    pub language: Option<String>,
    pub configurable: bool,
    pub restart_required: bool,
    /// The Windows display languages, which `--lang` replaces in `navigator.languages`; empty
    /// elsewhere. The display language's Auto setting follows these instead.
    pub system_languages: Vec<String>,
}

fn status(launch: &LaunchState, stored: Option<String>) -> SpellCheckLanguageStatus {
    if !launch.configurable {
        return SpellCheckLanguageStatus {
            language: None,
            configurable: false,
            restart_required: false,
            system_languages: Vec::new(),
        };
    }
    // Linux applies a change at once, so only Windows ever waits for a restart.
    let restart_required = cfg!(windows) && stored != launch.language;
    SpellCheckLanguageStatus {
        language: stored,
        configurable: true,
        restart_required,
        system_languages: system_languages(),
    }
}

#[cfg(windows)]
fn system_languages() -> Vec<String> {
    use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};

    let mut count = 0u32;
    let mut len = 0u32;
    // SAFETY: a null buffer asks only for the length, which sizes the second call.
    if unsafe {
        GetUserPreferredUILanguages(
            MUI_LANGUAGE_NAME,
            &mut count,
            std::ptr::null_mut(),
            &mut len,
        )
    } == 0
    {
        return Vec::new();
    }
    let mut buffer = vec![0u16; len as usize];
    // SAFETY: the buffer holds the `len` UTF-16 units the first call asked for.
    if unsafe {
        GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, buffer.as_mut_ptr(), &mut len)
    } == 0
    {
        return Vec::new();
    }
    buffer
        .split(|&unit| unit == 0)
        .filter_map(|name| normalize(&String::from_utf16_lossy(name)))
        .collect()
}

#[cfg(not(windows))]
fn system_languages() -> Vec<String> {
    Vec::new()
}

fn config_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))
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

/// An empty or missing language goes back to the system language.
#[tauri::command]
pub fn set_spellcheck_language(
    app: tauri::AppHandle,
    launch: tauri::State<'_, LaunchState>,
    language: Option<String>,
) -> Result<SpellCheckLanguageStatus, String> {
    if !launch.configurable {
        return Err("The spell check language cannot be changed here".to_string());
    }
    let language = match language.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(text) => Some(normalize(text).ok_or_else(|| format!("Not a language tag: {text:?}"))?),
    };
    write_setting(&config_dir(&app)?, language.as_deref())?;
    #[cfg(target_os = "linux")]
    apply_linux(&app, language.as_deref());
    info!(
        "Spell check language saved: {}",
        language.as_deref().unwrap_or("system")
    );
    Ok(status(&launch, language))
}

/// Process-wide in WebKit; deferred like the launch-time call because loading a dictionary blocks.
#[cfg(target_os = "linux")]
pub fn apply_linux(app: &tauri::AppHandle, language: Option<&str>) {
    use webkit2gtk::{WebContextExt, WebViewExt};

    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    let languages = webkit_languages(language);
    let result = window.with_webview(move |webview| {
        if let Some(context) = webview.inner().context() {
            glib::idle_add_local_once(move || {
                let languages: Vec<&str> = languages.iter().map(String::as_str).collect();
                context.set_spell_checking_languages(&languages);
            });
        }
    });
    if let Err(error) = result {
        warn!("Could not apply the spell check language: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_normalized_and_anything_else_is_rejected() {
        for (text, expected) in [
            ("en-US", "en-US"),
            (" en_us \n", "en-US"),
            ("EN", "en"),
            ("pt-br", "pt-BR"),
            ("zh-hant-tw", "zh-Hant-TW"),
            ("es-419", "es-419"),
            ("fil", "fil"),
        ] {
            assert_eq!(normalize(text).as_deref(), Some(expected), "{text:?}");
        }
        for text in [
            "",
            "e",
            "english",
            "en-",
            "en--US",
            "en US",
            "en-US --disable-gpu",
            "en-US\"",
            "1n-US",
            "en-toolongpart",
            "en-US-aaaa-bbbb-cccc",
        ] {
            assert_eq!(normalize(text), None, "{text:?}");
        }
    }

    #[test]
    fn the_setting_defaults_to_the_system_language_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_setting(dir.path()), None);
        write_setting(dir.path(), Some("en-US")).unwrap();
        assert_eq!(read_setting(dir.path()).as_deref(), Some("en-US"));
        assert_eq!(
            fs::read_to_string(setting_path(dir.path())).unwrap(),
            "en-US\n"
        );
        write_setting(dir.path(), None).unwrap();
        assert!(!setting_path(dir.path()).exists());
        assert_eq!(read_setting(dir.path()), None);
        // Going back to the system language twice is not an error.
        write_setting(dir.path(), None).unwrap();
    }

    #[test]
    fn an_invalid_file_reads_as_the_system_language() {
        let dir = tempfile::tempdir().unwrap();
        for text in ["\n", "english", "en-US --disable-gpu", "--lang=en"] {
            fs::write(setting_path(dir.path()), text).unwrap();
            assert_eq!(read_setting(dir.path()), None, "{text:?}");
        }
        fs::write(setting_path(dir.path()), "de_de\n").unwrap();
        assert_eq!(read_setting(dir.path()).as_deref(), Some("de-DE"));
    }

    #[test]
    fn the_windows_arguments_keep_wrys_defaults_and_the_gpu_switch() {
        assert_eq!(with_windows_lang(None, None), None);
        assert_eq!(
            with_windows_lang(Some("--a".into()), None).as_deref(),
            Some("--a")
        );
        let lang = with_windows_lang(None, Some("en-US")).unwrap();
        assert_eq!(
            lang,
            format!(
                "{} --lang=en-US",
                crate::gpu_rendering::WEBVIEW2_DEFAULT_ARGS
            )
        );
        let off = crate::gpu_rendering::windows_main_browser_args(
            crate::gpu_rendering::GpuRendering::Off,
        );
        let both = with_windows_lang(off, Some("de-DE")).unwrap();
        assert!(
            both.starts_with(crate::gpu_rendering::WEBVIEW2_DEFAULT_ARGS),
            "{both}"
        );
        assert!(
            both.contains("--disable-gpu") && both.ends_with("--lang=de-DE"),
            "{both}"
        );
    }

    #[test]
    fn webkit_gets_enchant_names_or_the_locale_default() {
        assert!(webkit_languages(None).is_empty());
        assert_eq!(webkit_languages(Some("en-US")), vec!["en_US".to_string()]);
        assert_eq!(webkit_languages(Some("de")), vec!["de".to_string()]);
    }

    #[test]
    fn status_reports_a_pending_change_only_where_a_restart_applies_it() {
        let launch = LaunchState {
            language: None,
            configurable: true,
        };
        let same = status(&launch, None);
        assert!(same.configurable && !same.restart_required);
        let changed = status(&launch, Some("en-US".into()));
        assert_eq!(changed.language.as_deref(), Some("en-US"));
        assert_eq!(changed.restart_required, cfg!(windows));
        assert_eq!(
            serde_json::to_value(&changed).unwrap(),
            serde_json::json!({
                "language": "en-US",
                "configurable": true,
                "restartRequired": cfg!(windows),
                "systemLanguages": changed.system_languages,
            })
        );
        let fixed = LaunchState {
            language: None,
            configurable: false,
        };
        let reported = status(&fixed, Some("en-US".into()));
        assert!(!reported.configurable && !reported.restart_required);
        assert_eq!(reported.language, None);
        assert!(reported.system_languages.is_empty());
    }

    #[test]
    fn system_languages_are_reported_only_on_windows() {
        let languages = system_languages();
        assert_eq!(!languages.is_empty(), cfg!(windows), "{languages:?}");
        assert!(languages
            .iter()
            .all(|tag| normalize(tag).as_ref() == Some(tag)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_ignores_a_stored_language() {
        let dir = tempfile::tempdir().unwrap();
        write_setting(dir.path(), Some("en-US")).unwrap();
        assert_eq!(launch_setting(Some(dir.path())), None);
    }
}
