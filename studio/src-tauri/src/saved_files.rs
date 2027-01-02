use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, Manager, Runtime, State};

const SAVED_EVENT: &str = "file-saved";
const MAX_SAVED: usize = 64;

#[derive(Default)]
pub struct SavedFiles(Mutex<Vec<(String, PathBuf)>>);

#[derive(Clone, Debug, PartialEq, Serialize)]
struct SavedFile {
    id: String,
    name: String,
    folder: String,
    count: usize,
    openable: bool,
}

impl SavedFiles {
    fn add(&self, path: &Path) -> String {
        let mut files = self.0.lock().unwrap();
        let known = files.iter().position(|(_, saved)| saved == path);
        let entry = match known {
            Some(at) => files.remove(at),
            None => (format!("{:032x}", rand::random::<u128>()), path.into()),
        };
        let id = entry.0.clone();
        files.push(entry);
        let excess = files.len().saturating_sub(MAX_SAVED);
        files.drain(..excess);
        id
    }

    fn existing(&self, id: &str) -> Result<PathBuf, String> {
        let files = self.0.lock().unwrap();
        files
            .iter()
            .find(|(known, path)| known == id && path.is_file())
            .map(|(_, path)| path.clone())
            .ok_or_else(|| "The file was moved or deleted.".to_string())
    }
}

fn describe(id: String, path: &Path, count: usize) -> SavedFile {
    let text = |name: &std::ffi::OsStr| name.to_string_lossy().into_owned();
    let folder = path.parent().unwrap_or(path);
    SavedFile {
        id,
        name: path.file_name().map(text).unwrap_or_default(),
        folder: text(folder.file_name().unwrap_or(folder.as_os_str())),
        count,
        openable: count == 1 && !crate::browser_downloads::runs_code(path),
    }
}

pub(crate) fn announce<R: Runtime>(app: &AppHandle<R>, path: &Path, count: usize) {
    let id = app.state::<SavedFiles>().add(path);
    if let Err(error) = app.emit_to("main", SAVED_EVENT, describe(id, path, count)) {
        log::warn!("Could not announce a saved file: {error}");
    }
}

/// For a chat window, which cannot call the two commands below.
pub(crate) fn announce_in(webview: &tauri::Webview, path: &Path) {
    crate::chat_windows::send(webview, SAVED_EVENT, &describe(String::new(), path, 1));
}

#[tauri::command]
pub fn saved_file_reveal(
    webview: tauri::Webview,
    saved: State<'_, SavedFiles>,
    id: String,
) -> Result<(), String> {
    crate::native_intents::ensure_main_window(&webview)?;
    crate::native_intents::reveal_in_file_manager(&saved.existing(&id)?)
}

#[tauri::command]
pub fn saved_file_open(
    webview: tauri::Webview,
    saved: State<'_, SavedFiles>,
    id: String,
) -> Result<(), String> {
    crate::native_intents::ensure_main_window(&webview)?;
    let path = saved.existing(&id)?;
    if crate::browser_downloads::runs_code(&path) {
        return Err("Programs and scripts open from their folder.".to_string());
    }
    crate::process::open_detached(&path).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_file_keeps_its_id_and_a_deleted_one_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let (one, two) = (folder.path().join("a.png"), folder.path().join("b.png"));
        std::fs::write(&one, b"a").unwrap();
        std::fs::write(&two, b"b").unwrap();
        let saved = SavedFiles::default();
        let first = saved.add(&one);
        assert_ne!(first, saved.add(&two));
        assert_eq!(first, saved.add(&one));
        assert_eq!(saved.existing(&first).unwrap(), one);
        std::fs::remove_file(&one).unwrap();
        assert!(saved.existing(&first).is_err());
        assert!(saved.existing("unknown").is_err());
    }

    #[test]
    fn only_the_newest_files_are_kept() {
        let saved = SavedFiles::default();
        for index in 0..MAX_SAVED + 5 {
            saved.add(Path::new(&format!("/tmp/{index}.png")));
        }
        assert_eq!(saved.0.lock().unwrap().len(), MAX_SAVED);
    }

    #[test]
    fn programs_and_groups_of_files_offer_only_their_folder() {
        let path = |name: &str| Path::new("/home/me/Downloads").join(name);
        let one = describe("1".into(), &path("chart.png"), 1);
        assert_eq!(
            (one.name.as_str(), one.folder.as_str()),
            ("chart.png", "Downloads")
        );
        assert!(one.openable);
        assert!(!describe("1".into(), &path("run.command"), 1).openable);
        assert!(!describe("1".into(), &path("chart.png"), 3).openable);
    }
}
