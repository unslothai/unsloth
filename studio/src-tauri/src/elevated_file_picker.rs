// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};
use tauri::ipc::Response;
use tauri::AppHandle;
use tauri_plugin_dialog::{DialogExt, FilePath};

use crate::native_intents::{attachment_mime_type, ensure_main_window, open_attachment_file};
use crate::native_path_policy::{open_file_identity, stable_path_identity};

const TOKEN_TTL: Duration = Duration::from_secs(10 * 60);
const MAX_FOLDER_FILES: usize = 10_000;
const MAX_FOLDER_DEPTH: usize = 32;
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickRequest {
    multiple: bool,
    directory: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PickedFile {
    token: String,
    name: String,
    mime_type: &'static str,
    last_modified_ms: u64,
    relative_path: Option<String>,
    /// Set (and `token` empty) when this entry could not be registered; the rest still go.
    error: Option<String>,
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

fn modified_ms(metadata: &std::fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(|| path.to_string_lossy(), |name| name.to_string_lossy())
        .into_owned()
}

/// Regular files under `root` with their "<root>/<sub>/<name>" paths; links are skipped.
fn folder_files(root: &Path) -> Result<Vec<(PathBuf, Option<String>)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), display_name(root), 0_usize)];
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
            let relative = format!("{prefix}/{}", child.file_name().to_string_lossy());
            if kind.is_dir() && !kind.is_symlink() {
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
                out.push((child.path(), Some(relative)));
            }
        }
        stack.extend(subdirs.into_iter().rev());
    }
    Ok(out)
}

impl ElevatedPickRegistry {
    /// `boundary`: a folder pick's canonical root; an entry resolving outside it is refused.
    fn register(
        &self,
        picks: Vec<(PathBuf, Option<String>)>,
        boundary: Option<&Path>,
    ) -> Result<Vec<PickedFile>, String> {
        let now = Instant::now();
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Picker state is unavailable.")?;
        entries.retain(|_, entry| entry.expires > now);
        let mut files = Vec::with_capacity(picks.len());
        for (picked, relative_path) in picks {
            let mut file = PickedFile {
                token: String::new(),
                name: display_name(&picked),
                mime_type: mime_type(&picked),
                last_modified_ms: 0,
                relative_path,
                error: None,
            };
            match fingerprint(&picked, boundary) {
                Ok(entry) => {
                    file.token = hex_token();
                    file.last_modified_ms = entry.modified_ms;
                    entries.insert(
                        file.token.clone(),
                        PickedEntry {
                            expires: now + TOKEN_TTL,
                            ..entry
                        },
                    );
                }
                Err(error) => file.error = Some(format!("Could not open {}: {error}", file.name)),
            }
            files.push(file);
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
}

// The chat table reads SVG as text and lacks a few image types that image pickers check for.
fn mime_type(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("jfif") => "image/jpeg",
        Some("apng") => "image/apng",
        _ => attachment_mime_type(path).unwrap_or(""),
    }
}

fn fingerprint(picked: &Path, boundary: Option<&Path>) -> Result<PickedEntry, String> {
    let path = picked.canonicalize().map_err(|error| error.to_string())?;
    if boundary.is_some_and(|root| !path.starts_with(root)) {
        return Err("it leads outside the chosen folder".to_string());
    }
    let metadata = std::fs::metadata(&path).map_err(|error| error.to_string())?;
    Ok(PickedEntry {
        identity: stable_path_identity(&path)?,
        size: metadata.len(),
        modified_ms: modified_ms(&metadata),
        path,
        expires: Instant::now(),
    })
}

fn hex_token() -> String {
    rand::random::<[u8; 24]>()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

async fn ask<T: Send + 'static>(
    show: impl FnOnce(Box<dyn FnOnce(Option<T>) + Send>),
) -> Result<Option<T>, String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    show(Box::new(move |value| {
        let _ = tx.send(value);
    }));
    rx.await.map_err(|_| "Dialog closed".to_string())
}

/// `None` = the dialog was cancelled.
#[tauri::command]
pub async fn pick_elevated_files(
    webview: tauri::Webview,
    app: AppHandle,
    registry: tauri::State<'_, ElevatedPickRegistry>,
    request: PickRequest,
) -> Result<Option<Vec<PickedFile>>, String> {
    ensure_main_window(&webview)?;
    let dialog = app.dialog().file().set_parent(&webview.window());
    let local = |path: FilePath| {
        path.into_path()
            .map_err(|_| "Only local files are supported.")
    };
    let mut boundary = None;
    let picks = if request.directory {
        let Some(folder) = ask(|done| dialog.pick_folder(done)).await? else {
            return Ok(None);
        };
        let folder = local(folder)?
            .canonicalize()
            .map_err(|error| format!("Could not open the folder: {error}"))?;
        boundary = Some(folder.clone());
        tokio::task::spawn_blocking(move || folder_files(&folder))
            .await
            .map_err(|_| "The folder reader stopped unexpectedly.".to_string())??
    } else {
        let paths = if request.multiple {
            ask(|done| dialog.pick_files(done)).await?
        } else {
            ask(|done| dialog.pick_file(done))
                .await?
                .map(|path| vec![path])
        };
        let Some(paths) = paths else {
            return Ok(None);
        };
        paths
            .into_iter()
            .map(|path| local(path).map(|path| (path, None)))
            .collect::<Result<_, _>>()?
    };
    registry.register(picks, boundary.as_deref()).map(Some)
}

/// The picked file's bytes, as an ArrayBuffer on the page. Each token reads once.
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

// The file can change after the pick: refuse a link or junction swapped in, or a different file.
fn read_picked(entry: &PickedEntry) -> Result<Vec<u8>, String> {
    let name = display_name(&entry.path);
    if entry.size > MAX_FILE_BYTES {
        return Err(format!(
            "{name} is larger than 2 GB, which the app cannot attach."
        ));
    }
    let changed = || format!("{name} changed after it was chosen. Choose it again.");
    let file = open_attachment_file(&entry.path).map_err(|_| changed())?;
    let metadata = file.metadata().map_err(|_| changed())?;
    if metadata.len() != entry.size
        || modified_ms(&metadata) != entry.modified_ms
        || open_file_identity(&file).ok().as_ref() != Some(&entry.identity)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = crate::native_path_policy::scratch_root().join(format!(
            "unsloth-elevated-pick-{name}-{}-{}",
            std::process::id(),
            hex_token()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pick_one(path: &Path) -> (ElevatedPickRegistry, PickedFile) {
        let registry = ElevatedPickRegistry::default();
        let mut picked = registry
            .register(vec![(path.to_path_buf(), None)], None)
            .unwrap();
        (registry, picked.remove(0))
    }

    #[test]
    fn a_token_reads_its_file_once() {
        let dir = temp_dir("token");
        let file = dir.join("photo.png");
        fs::write(&file, b"PNGDATA").unwrap();
        let (registry, picked) = pick_one(&file);
        assert_eq!(
            (picked.name.as_str(), picked.mime_type),
            ("photo.png", "image/png")
        );
        let entry = registry.take(&picked.token).unwrap();
        assert_eq!(read_picked(&entry).unwrap(), b"PNGDATA");
        assert!(registry.take(&picked.token).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_changed_after_the_pick_is_refused() {
        let dir = temp_dir("changed");
        let file = dir.join("a.txt");
        fs::write(&file, b"one").unwrap();
        let (registry, picked) = pick_one(&file);
        fs::write(&file, b"longer").unwrap();
        let entry = registry.take(&picked.token).unwrap();
        assert!(read_picked(&entry)
            .unwrap_err()
            .contains("changed after it was chosen"));
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn links_never_widen_a_pick() {
        let dir = temp_dir("links");
        let root = dir.join("pick");
        let outside = dir.join("outside");
        fs::create_dir_all(root.join("b")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"s").unwrap();
        for name in ["z.png", "a.png", "b/c.png"] {
            fs::write(root.join(name), b"x").unwrap();
        }
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("secret.txt")).unwrap();
        let relative: Vec<_> = folder_files(&root)
            .unwrap()
            .into_iter()
            .filter_map(|(_, relative)| relative)
            .collect();
        assert_eq!(relative, ["pick/a.png", "pick/z.png", "pick/b/c.png"]);

        let file = root.join("a.png");
        let (registry, picked) = pick_one(&file);
        fs::remove_file(&file).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), &file).unwrap();
        assert!(read_picked(&registry.take(&picked.token).unwrap()).is_err());

        // A subfolder swapped for a link after the walk: that entry is refused, the rest still go.
        let root = root.canonicalize().unwrap();
        let files = folder_files(&root).unwrap();
        fs::rename(root.join("b"), dir.join("moved")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("b")).unwrap();
        fs::write(outside.join("c.png"), b"x").unwrap();
        let picked = ElevatedPickRegistry::default()
            .register(files, Some(&root))
            .unwrap();
        let refused: Vec<_> = picked.iter().filter(|file| file.error.is_some()).collect();
        assert_eq!(refused.len(), 1);
        assert!(refused[0].token.is_empty());
        assert!(refused[0]
            .error
            .as_deref()
            .unwrap()
            .contains("outside the chosen folder"));
        assert_eq!(
            picked.iter().filter(|file| !file.token.is_empty()).count(),
            1
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn folders_nested_past_the_limit_are_refused() {
        let dir = temp_dir("deep");
        let leaf = (0..MAX_FOLDER_DEPTH)
            .fold(dir.join("deep"), |path, level| path.join(level.to_string()));
        fs::create_dir_all(&leaf).unwrap();
        fs::write(leaf.join("x.png"), b"x").unwrap();
        assert!(folder_files(&dir.join("deep"))
            .unwrap_err()
            .contains("levels deep"));
        let _ = fs::remove_dir_all(dir);
    }

    // GitHub's Windows runners are elevated; .NET reads the same token.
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
