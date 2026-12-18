// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};
use tauri::ipc::Response;
use tauri::AppHandle;
use tauri_plugin_dialog::DialogExt;

use crate::native_intents::{ensure_main_window, open_attachment_file};
use crate::native_path_policy::stable_path_identity;
use std::io::Read;

const TOKEN_TTL: Duration = Duration::from_secs(10 * 60);
const MAX_FOLDER_FILES: usize = 10_000;
const MAX_FOLDER_DEPTH: usize = 32;
const MAX_FILTER_EXTENSIONS: usize = 512;
// A browser File holds the whole payload in memory, so larger picks are refused.
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Default)]
pub struct ElevatedPickRegistry {
    entries: Mutex<HashMap<String, PickedEntry>>,
}

struct PickedEntry {
    path: PathBuf,
    size: u64,
    modified_ms: u64,
    identity: (String, String),
    expires: Instant,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickRequest {
    #[serde(default)]
    extensions: Vec<String>,
    #[serde(default)]
    multiple: bool,
    #[serde(default)]
    directory: bool,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PickedFile {
    token: String,
    name: String,
    size: u64,
    last_modified_ms: u64,
    relative_path: Option<String>,
}

#[cfg(windows)]
pub fn process_is_elevated() -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    let mut token = std::ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return false;
    }
    let mut elevation = TOKEN_ELEVATION { TokenIsElevated: 0 };
    let mut written = 0_u32;
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenElevation,
            (&mut elevation as *mut TOKEN_ELEVATION).cast(),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut written,
        )
    };
    unsafe { CloseHandle(token) };
    ok != 0 && elevation.TokenIsElevated != 0
}

#[cfg(not(windows))]
pub fn process_is_elevated() -> bool {
    false
}

#[tauri::command]
pub fn desktop_file_picker_elevated(webview: tauri::Webview) -> Result<bool, String> {
    ensure_main_window(&webview)?;
    Ok(process_is_elevated())
}

fn clean_extensions(extensions: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in extensions {
        let ext = raw.trim().trim_start_matches('.').to_ascii_lowercase();
        let valid = !ext.is_empty()
            && ext.len() <= 32
            && ext
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'));
        if valid && !out.contains(&ext) {
            out.push(ext);
        }
        if out.len() == MAX_FILTER_EXTENSIONS {
            break;
        }
    }
    out
}

fn new_token() -> String {
    rand::random::<[u8; 24]>()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn modified_ms(metadata: &std::fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

/// Regular files under `root`; symlinks are skipped so a folder pick never leaves it.
fn folder_files(root: &Path) -> Result<Vec<(PathBuf, String)>, String> {
    let root_name = display_name(root);
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), root_name, 0_usize)];
    while let Some((dir, prefix, depth)) = stack.pop() {
        let mut children: Vec<_> = std::fs::read_dir(&dir)
            .map_err(|error| format!("Could not read {}: {error}", dir.display()))?
            .filter_map(Result::ok)
            .collect();
        children.sort_by_key(|entry| entry.file_name());
        let mut subdirs = Vec::new();
        for child in children {
            let Ok(kind) = child.file_type() else {
                continue;
            };
            let name = child.file_name().to_string_lossy().into_owned();
            let relative = format!("{prefix}/{name}");
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() {
                if depth + 1 == MAX_FOLDER_DEPTH {
                    return Err(format!(
                        "That folder nests more than {MAX_FOLDER_DEPTH} levels deep. Choose a smaller folder."
                    ));
                }
                subdirs.push((child.path(), relative, depth + 1));
            } else if kind.is_file() {
                if out.len() == MAX_FOLDER_FILES {
                    return Err(format!(
                        "That folder has more than {MAX_FOLDER_FILES} files. Choose a smaller folder."
                    ));
                }
                out.push((child.path(), relative));
            }
        }
        stack.extend(subdirs.into_iter().rev());
    }
    Ok(out)
}

impl ElevatedPickRegistry {
    fn register(&self, picks: Vec<(PathBuf, Option<String>)>) -> Result<Vec<PickedFile>, String> {
        let now = Instant::now();
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Picker state is unavailable.")?;
        entries.retain(|_, entry| entry.expires > now);
        let mut files = Vec::with_capacity(picks.len());
        for (picked, relative_path) in picks {
            let unavailable =
                |error: std::io::Error| format!("Could not open {}: {error}", picked.display());
            let path = picked.canonicalize().map_err(unavailable)?;
            let metadata = std::fs::metadata(&path).map_err(unavailable)?;
            if !metadata.is_file() {
                continue;
            }
            let token = new_token();
            files.push(PickedFile {
                token: token.clone(),
                name: display_name(&picked),
                size: metadata.len(),
                last_modified_ms: modified_ms(&metadata),
                relative_path,
            });
            entries.insert(
                token,
                PickedEntry {
                    identity: stable_path_identity(&path)?,
                    size: metadata.len(),
                    modified_ms: modified_ms(&metadata),
                    path,
                    expires: now + TOKEN_TTL,
                },
            );
        }
        Ok(files)
    }

    fn take(&self, token: &str) -> Result<PickedEntry, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Picker state is unavailable.")?;
        match entries.remove(token) {
            Some(entry) if entry.expires > Instant::now() => Ok(entry),
            _ => Err("That file is no longer available. Choose it again.".to_string()),
        }
    }

    fn release(&self, tokens: &[String]) {
        if let Ok(mut entries) = self.entries.lock() {
            for token in tokens {
                entries.remove(token);
            }
        }
    }
}

#[tauri::command]
pub async fn pick_elevated_files(
    webview: tauri::Webview,
    app: AppHandle,
    registry: tauri::State<'_, ElevatedPickRegistry>,
    request: PickRequest,
) -> Result<Option<Vec<PickedFile>>, String> {
    ensure_main_window(&webview)?;
    let mut dialog = app.dialog().file().set_parent(&webview.window());
    let picks: Vec<(PathBuf, Option<String>)> = if request.directory {
        let (tx, rx) = tokio::sync::oneshot::channel();
        dialog.pick_folder(move |path| {
            let _ = tx.send(path);
        });
        let Some(folder) = rx.await.map_err(|_| "Dialog closed".to_string())? else {
            return Ok(None);
        };
        let folder = folder
            .into_path()
            .map_err(|_| "Only local folders are supported.".to_string())?;
        tokio::task::spawn_blocking(move || folder_files(&folder))
            .await
            .map_err(|_| "The folder reader stopped unexpectedly.".to_string())??
            .into_iter()
            .map(|(path, relative)| (path, Some(relative)))
            .collect()
    } else {
        let extensions = clean_extensions(&request.extensions);
        if !extensions.is_empty() {
            let refs: Vec<&str> = extensions.iter().map(String::as_str).collect();
            dialog = dialog.add_filter("Supported files", &refs);
        }
        dialog = dialog.add_filter("All files", &["*"]);
        let (tx, rx) = tokio::sync::oneshot::channel();
        if request.multiple {
            dialog.pick_files(move |paths| {
                let _ = tx.send(paths);
            });
        } else {
            dialog.pick_file(move |path| {
                let _ = tx.send(path.map(|path| vec![path]));
            });
        }
        let Some(paths) = rx.await.map_err(|_| "Dialog closed".to_string())? else {
            return Ok(None);
        };
        paths
            .into_iter()
            .filter_map(|path| path.into_path().ok())
            .map(|path| (path, None))
            .collect()
    };
    registry.register(picks).map(Some)
}

#[tauri::command]
pub async fn read_elevated_file(
    webview: tauri::Webview,
    registry: tauri::State<'_, ElevatedPickRegistry>,
    token: String,
) -> Result<Response, String> {
    ensure_main_window(&webview)?;
    let entry = registry.take(&token)?;
    tokio::task::spawn_blocking(move || read_picked(&entry))
        .await
        .map_err(|_| "The file reader stopped unexpectedly.".to_string())?
        .map(Response::new)
}

// The folder can change after the pick: refuse a link or junction swapped in, or a different file.
fn read_picked(entry: &PickedEntry) -> Result<Vec<u8>, String> {
    let name = display_name(&entry.path);
    let changed = || format!("{name} changed after it was chosen. Choose it again.");
    if entry.size > MAX_FILE_BYTES {
        return Err(format!(
            "{name} is larger than 2 GB, which the app cannot attach."
        ));
    }
    let file = open_attachment_file(&entry.path).map_err(|_| changed())?;
    let metadata = file.metadata().map_err(|_| changed())?;
    if !metadata.is_file()
        || metadata.len() != entry.size
        || modified_ms(&metadata) != entry.modified_ms
        || stable_path_identity(&entry.path).ok().as_ref() != Some(&entry.identity)
    {
        return Err(changed());
    }
    let mut bytes = Vec::with_capacity(entry.size as usize);
    file.take(entry.size + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read {name}: {error}"))?;
    if bytes.len() as u64 != entry.size {
        return Err(changed());
    }
    Ok(bytes)
}

#[tauri::command]
pub fn release_elevated_files(
    webview: tauri::Webview,
    registry: tauri::State<'_, ElevatedPickRegistry>,
    tokens: Vec<String>,
) -> Result<(), String> {
    ensure_main_window(&webview)?;
    registry.release(&tokens);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = crate::native_path_policy::scratch_root().join(format!(
            "unsloth-elevated-pick-{name}-{}-{}",
            std::process::id(),
            new_token()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn extensions_are_normalised_deduplicated_and_validated() {
        let long = "x".repeat(40);
        let raw = [
            ".PNG",
            "png",
            "jpg",
            "tar.gz",
            "../evil",
            "a b",
            "",
            "*",
            long.as_str(),
        ]
        .map(String::from);
        assert_eq!(clean_extensions(&raw), ["png", "jpg", "tar.gz"]);
    }

    #[test]
    fn a_token_reads_once_and_unknown_tokens_fail() {
        let dir = temp_dir("token");
        let file = dir.join("photo.png");
        fs::write(&file, b"PNGDATA").unwrap();
        let registry = ElevatedPickRegistry::default();
        let picked = registry.register(vec![(file.clone(), None)]).unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].name, "photo.png");
        assert_eq!(picked[0].size, 7);
        assert_eq!(picked[0].relative_path, None);
        let entry = registry.take(&picked[0].token).unwrap();
        assert_eq!(read_picked(&entry).unwrap(), b"PNGDATA");
        assert!(registry.take(&picked[0].token).is_err());
        assert!(registry.take("not-a-token").is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_changed_after_the_pick_is_refused() {
        let dir = temp_dir("changed");
        let file = dir.join("a.txt");
        fs::write(&file, b"one").unwrap();
        let registry = ElevatedPickRegistry::default();
        let picked = registry.register(vec![(file.clone(), None)]).unwrap();
        fs::write(&file, b"longer").unwrap();
        let entry = registry.take(&picked[0].token).unwrap();
        assert!(read_picked(&entry)
            .unwrap_err()
            .contains("changed after it was chosen"));
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_swapped_in_after_the_pick_is_refused() {
        let dir = temp_dir("swap");
        let file = dir.join("a.txt");
        let secret = dir.join("secret.txt");
        fs::write(&file, b"pub").unwrap();
        fs::write(&secret, b"sec").unwrap();
        let registry = ElevatedPickRegistry::default();
        let picked = registry.register(vec![(file.clone(), None)]).unwrap();
        fs::remove_file(&file).unwrap();
        std::os::unix::fs::symlink(&secret, &file).unwrap();
        let entry = registry.take(&picked[0].token).unwrap();
        assert!(read_picked(&entry).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn released_tokens_cannot_be_read() {
        let dir = temp_dir("release");
        let file = dir.join("a.txt");
        fs::write(&file, b"a").unwrap();
        let registry = ElevatedPickRegistry::default();
        let picked = registry.register(vec![(file, None)]).unwrap();
        registry.release(&[picked[0].token.clone()]);
        assert!(registry.take(&picked[0].token).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn folder_files_keep_relative_paths_in_name_order() {
        let dir = temp_dir("folder");
        let root = dir.join("shots");
        fs::create_dir_all(root.join("b")).unwrap();
        fs::write(root.join("z.png"), b"z").unwrap();
        fs::write(root.join("a.png"), b"a").unwrap();
        fs::write(root.join("b").join("c.png"), b"c").unwrap();
        let relative: Vec<String> = folder_files(&root)
            .unwrap()
            .into_iter()
            .map(|(_, relative)| relative)
            .collect();
        assert_eq!(relative, ["shots/a.png", "shots/z.png", "shots/b/c.png"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn folder_files_refuse_folders_nested_past_the_limit() {
        let dir = temp_dir("deep");
        let root = dir.join("deep");
        let mut leaf = root.clone();
        for level in 0..MAX_FOLDER_DEPTH {
            leaf = leaf.join(format!("{level}"));
        }
        fs::create_dir_all(&leaf).unwrap();
        fs::write(leaf.join("x.png"), b"x").unwrap();
        assert!(folder_files(&root).unwrap_err().contains("levels deep"));
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn folder_files_skip_links_out_of_the_folder() {
        let dir = temp_dir("links");
        let root = dir.join("pick");
        let outside = dir.join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"s").unwrap();
        fs::write(root.join("kept.txt"), b"k").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("secret.txt")).unwrap();
        let relative: Vec<String> = folder_files(&root)
            .unwrap()
            .into_iter()
            .map(|(_, relative)| relative)
            .collect();
        assert_eq!(relative, ["pick/kept.txt"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(not(windows))]
    #[test]
    fn only_windows_reports_elevation() {
        assert!(!process_is_elevated());
    }

    #[cfg(windows)]
    #[test]
    fn elevation_matches_the_administrator_role() {
        let output = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)",
            ])
            .output()
            .expect("powershell runs");
        let role = String::from_utf8_lossy(&output.stdout)
            .trim()
            .eq_ignore_ascii_case("true");
        assert_eq!(process_is_elevated(), role);
    }
}
