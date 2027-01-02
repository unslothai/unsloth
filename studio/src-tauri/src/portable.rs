// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! A portable build: this executable is in `<root>/app/<build>/desktop`, next to its own Python, and
//! everything it writes goes to `<root>/data`. There is nothing to install, repair or register.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use log::{info, warn};

const IDENTIFIER: &str = "ai.unsloth.portable";
/// Safe path and no user packages: only the bundled Python's own.
pub(crate) const CLI_ARGS: &[&str] = &["-P", "-s", "-B", "-X", "utf8", "-m", "unsloth_cli"];
/// The desktop this one replaces; it holds the single-instance lock until it is gone.
const REPLACES_ENV: &str = "UNSLOTH_PORTABLE_REPLACES_PID";
const REPLACE_TIMEOUT: Duration = Duration::from_secs(30);
/// What the launcher redirected for the window only, with the value of the computer in the second name.
#[cfg(not(windows))]
const REDIRECTED: &[(&str, &str)] = &[
    ("XDG_CACHE_HOME", "UNSLOTH_HOST_CACHE"),
    ("XDG_DATA_HOME", "UNSLOTH_HOST_DATA"),
    ("CFFIXED_USER_HOME", ""),
];

static FOLDER_ERROR: OnceLock<String> = OnceLock::new();
static RELAUNCH: AtomicBool = AtomicBool::new(false);

pub(crate) struct Portable {
    root: PathBuf,
    build: PathBuf,
}

fn find(exe: &Path) -> Option<Portable> {
    let build = exe
        .ancestors()
        .find(|folder| folder.join("portable.json").is_file())?;
    let versions = build.parent()?;
    (versions.file_name()? == "app").then_some(())?;
    Some(Portable {
        root: versions.parent()?.to_path_buf(),
        build: build.to_path_buf(),
    })
}

pub(crate) fn portable() -> Option<&'static Portable> {
    static FOUND: OnceLock<Option<Portable>> = OnceLock::new();
    FOUND
        .get_or_init(|| find(&std::env::current_exe().ok()?))
        .as_ref()
}

impl Portable {
    /// The single-instance lock has this name, so each folder has a window of its own.
    pub(crate) fn identifier(&self) -> String {
        let root = self.root.canonicalize().unwrap_or_else(|_| self.root.clone());
        let hash = crate::desktop_backend_owner::token_sha256(&root.to_string_lossy());
        // A part of a D-Bus name cannot start with a digit.
        format!("{IDENTIFIER}.f{}", &hash[..16])
    }

    /// A copy would take the server of the original for its own, because their install ids are the same.
    fn drop_id_of_another_folder(&self) {
        let state = std::fs::read_to_string(self.root.join("data").join("portable-state.json"));
        let state: serde_json::Value =
            serde_json::from_str(&state.unwrap_or_default()).unwrap_or_default();
        let Some(was) = state["root"].as_str() else {
            return;
        };
        if Path::new(was).canonicalize().ok() != self.root.canonicalize().ok() {
            let _ = std::fs::remove_file(self.studio_root().join("share").join("studio_install_id"));
        }
    }

    pub(crate) fn studio_root(&self) -> PathBuf {
        self.root.join("data").join("studio")
    }

    /// Settings, caches and the web view's storage of the desktop app.
    pub(crate) fn desktop_dir(&self) -> PathBuf {
        self.root.join("data").join("desktop")
    }

    pub(crate) fn webview_dir(&self) -> PathBuf {
        self.desktop_dir().join("webview")
    }

    pub(crate) fn python(&self) -> PathBuf {
        let name = if cfg!(windows) {
            "python.exe"
        } else {
            "bin/python3"
        };
        self.build.join("python").join(name)
    }

    fn named_build(&self, pointer: &str) -> Option<PathBuf> {
        let versions = self.root.join("app");
        let name = std::fs::read_to_string(versions.join(pointer)).ok()?;
        let name = name.trim();
        let build = versions.join(name);
        (!name.is_empty() && build.join("portable.json").is_file()).then_some(build)
    }

    fn previous(&self) -> Option<PathBuf> {
        self.named_build("previous.txt")
            .filter(|build| *build != self.build)
    }

    fn go_back(&self) -> std::io::Result<()> {
        let name = |build: &Path| build.file_name().map(|name| name.to_string_lossy().into_owned());
        let (Some(previous), Some(this)) = (self.previous().as_deref().and_then(name), name(&self.build))
        else {
            return Err(std::io::Error::other("There is no version to go back to."));
        };
        let versions = self.root.join("app");
        crate::gpu_rendering::write_atomically(&versions.join("previous.txt"), format!("{this}\n").as_bytes())?;
        crate::gpu_rendering::write_atomically(&versions.join("current.txt"), format!("{previous}\n").as_bytes())
    }

    #[cfg(windows)]
    fn serve_to_browser(&self) -> Result<(), String> {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;

        let port = (8888..9088)
            .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
            .ok_or("No free port was found.")?;
        let mut server = Command::new(self.python())
            .args(CLI_ARGS)
            .args(["studio", "-H", "127.0.0.1", "-p", &port.to_string()])
            .current_dir(&self.root)
            .creation_flags(CREATE_NEW_CONSOLE)
            .spawn()
            .map_err(|error| error.to_string())?;
        while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
            if let Ok(Some(status)) = server.try_wait() {
                return Err(format!("The Unsloth server stopped while starting ({status})."));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        open::that(format!("http://127.0.0.1:{port}")).map_err(|error| error.to_string())
    }

    /// The version that `current.txt` names, which after an update is not this one.
    fn start_current(&self) -> std::io::Result<()> {
        let build = self
            .named_build("current.txt")
            .unwrap_or_else(|| self.build.clone());
        info!("Starting {}", build.display());
        #[cfg(windows)]
        let mut command = {
            // The new app must outlive this one's kill-on-close job.
            crate::windows_job::suspend_for_update_installer()?;
            Command::new(build.join("desktop").join("Unsloth.exe"))
        };
        #[cfg(not(windows))]
        let mut command = {
            // Read by the shell: macOS may refuse to run a downloaded script directly.
            let mut shell = Command::new("/bin/sh");
            shell.arg(build.join("launch"));
            shell
        };
        #[cfg(target_os = "linux")]
        crate::process::scrub_appimage_launcher_env(&mut command);
        #[cfg(target_os = "macos")]
        restore_host_env(&mut command);
        command
            .env(REPLACES_ENV, std::process::id().to_string())
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map(|_| ())
    }
}

/// Programs of the computer get their own cache and data folders back.
#[cfg(not(windows))]
pub(crate) fn restore_host_env(command: &mut Command) {
    if portable().is_none() {
        return;
    }
    for (name, saved) in REDIRECTED {
        match std::env::var_os(saved).filter(|value| !value.is_empty()) {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
        if !saved.is_empty() {
            command.env_remove(saved);
        }
    }
}

/// First in `main`: waits for the app this one replaces and makes the folders nothing may fall back from.
pub(crate) fn prepare() {
    let Some(portable) = portable() else {
        return;
    };
    if let Some(pid) = std::env::var(REPLACES_ENV).ok().and_then(|pid| pid.parse().ok()) {
        std::env::remove_var(REPLACES_ENV);
        let started = Instant::now();
        while crate::process::backend_pid_is_running(pid) && started.elapsed() < REPLACE_TIMEOUT {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    for folder in [portable.studio_root(), portable.webview_dir()] {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        if let Err(error) = builder.create(&folder) {
            let _ = FOLDER_ERROR.set(format!(
                "Unsloth cannot write to {}.\n\n{error}\n\nMove the folder somewhere you can write to and start it again.",
                folder.display()
            ));
            return;
        }
    }
    portable.drop_id_of_another_folder();
}

/// Shown instead of the window, by the first code that can show anything.
pub(crate) fn folder_error() -> Option<&'static String> {
    FOLDER_ERROR.get()
}

/// Windows without WebView2: the server in a console window, and its page in the default browser.
#[cfg(windows)]
pub(crate) fn use_browser_without_webview() -> Option<Result<(), String>> {
    let portable = portable()?;
    let Err(missing) = tauri::webview_version() else {
        return None;
    };
    warn!("WebView2 is not available, using the browser: {missing}");
    Some(portable.serve_to_browser())
}

/// `<config>/<identifier>` of a normal install, for the code that runs before Tauri does.
pub(crate) fn config_dir(identifier: &str) -> Option<PathBuf> {
    match portable() {
        Some(portable) => Some(portable.desktop_dir()),
        None => dirs::config_dir().map(|dir| dir.join(identifier)),
    }
}

/// Tauri's own folders, except in a portable build. Windows does not let an app redirect them.
pub(crate) trait DesktopPaths {
    fn desktop_config_dir(&self) -> tauri::Result<PathBuf>;
    fn desktop_data_dir(&self) -> tauri::Result<PathBuf>;
    fn desktop_cache_dir(&self) -> tauri::Result<PathBuf>;
}

impl<R: tauri::Runtime> DesktopPaths for tauri::path::PathResolver<R> {
    fn desktop_config_dir(&self) -> tauri::Result<PathBuf> {
        portable().map_or_else(|| self.app_config_dir(), |portable| Ok(portable.desktop_dir()))
    }

    fn desktop_data_dir(&self) -> tauri::Result<PathBuf> {
        portable().map_or_else(|| self.app_local_data_dir(), |portable| Ok(portable.desktop_dir()))
    }

    fn desktop_cache_dir(&self) -> tauri::Result<PathBuf> {
        portable().map_or_else(
            || self.app_cache_dir(),
            |portable| Ok(portable.desktop_dir().join("cache")),
        )
    }
}

/// The page's storage holds paths too, such as the chosen download folder. The server moves those in the
/// data folder (`_follow_move` in portable.py), and cannot reach these. `entries` hold model ids or folders:
/// in names, in lists and in `fields`. Everything else can be text of the user, which stays as it is.
/// `id` is what `normalizeModelIdentity` makes of a path: run settings and nested names are looked up by it.
const FOLLOW_MOVE_SCRIPT: &str = r#"
window.__UNSLOTH_PORTABLE__ = true;
try {
  const key = "unsloth_portable_root", root = ROOT, was = localStorage.getItem(key);
  if (was && was !== root) {
    const entries = new RegExp("^unsloth(_(local_)?model_|_(pinned_models|embedding_pins|pins_synced|image_edit_model"
      + "|chat_pills_by_model|folder_browser_recent|composer_picker_quants_open|audio_model_options|audio_workspace)"
      + "|:images:(last-model|pending-load|component-files|.*-by-model$)|:audio:last-stt-model"
      + "|[.](studio[.]downloadDir|last-local-model|model-load))");
    const fields = new RegExp("^(id|over|key|repoId|displayRepoId|baseRepo|filename|vaeFile|textEncoderFiles"
      + "|specDraftModel|llamaExtraArgs|lastModelByWorkflow)$");
    const trim = (path) => path.replace(/[\\/]+$/, ""), old = trim(was);
    const id = (path) => /^([a-z]:|\\|\/mnt\/[a-z](\/|$))/i.test(path) ? path.replace(/\\/g, "/").toLowerCase() : path;
    const move = (text, asId) => {
      const start = /^((v2:)?\["|unsloth_\w+::)?/.exec(text)[0], end = start.length + old.length;
      const rest = text.slice(end);
      if (id(text.slice(start.length, end)) !== id(old) || !/^([\\/"]|$)/.test(rest)) return text;
      const to = asId || start.endsWith('"') ? id(root)
        : rest[0] === "/" && /^([a-z]:|\\)/i.test(root) ? root.replace(/\\/g, "/") : root;
      return start + (rest ? trim(to) : to) + rest;
    };
    const walk = (value, paths, asId) => typeof value === "string" ? (paths ? move(value) : value)
      : Array.isArray(value) ? value.map((item) => walk(item, paths))
      : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(
          ([name, item]) => [move(name, asId), walk(item, paths || fields.test(name))]))
      : value;
    for (const name of Object.keys(localStorage)) {
      if (!entries.test(name)) continue;
      try {
        const value = localStorage.getItem(name), to = move(name);
        const json = /^[[{]/.test(value) && JSON.parse(value);
        const moved = json ? JSON.stringify(walk(json, Array.isArray(json), name.endsWith("_run_settings"))) : move(value);
        // Storage can be full: the old entry goes only once the new one is there.
        if (to !== name || moved !== value) localStorage.setItem(to, moved);
        if (to !== name) localStorage.removeItem(name);
      } catch {}
    }
  }
  localStorage.setItem(key, root);
} catch {}
"#;

/// The configured window, with its storage in the data folder: the configuration takes no absolute path.
pub(crate) fn create_window(app: &tauri::App) -> tauri::Result<()> {
    let (Some(portable), Some(config)) = (portable(), app.config().app.windows.first()) else {
        return Ok(());
    };
    let root = serde_json::to_string(&portable.root.to_string_lossy())?;
    tauri::WebviewWindowBuilder::from_config(app, config)?
        .data_directory(portable.webview_dir())
        .initialization_script(FOLLOW_MOVE_SCRIPT.replace("ROOT", &root))
        .build()
        .map(|_| ())
}

/// For the commands that change an installed app. The interface does not offer them in a portable build.
pub(crate) fn refuse_changes() -> Result<(), String> {
    match portable() {
        Some(_) => Err("A portable build is only updated as a whole, from Settings > About.".to_string()),
        None => Ok(()),
    }
}

/// The version that can be started instead, for a start that failed.
#[tauri::command]
pub(crate) fn portable_previous() -> Option<String> {
    let build = portable()?.previous()?;
    Some(build.file_name()?.to_string_lossy().into_owned())
}

/// Quits after the usual questions, then starts the version in use or the one before it.
#[tauri::command]
pub(crate) fn portable_restart(app: tauri::AppHandle, previous: bool) -> bool {
    let Some(portable) = portable() else {
        return false;
    };
    crate::spawn_quit_confirmation(&app, None, move |app, proceed| {
        if !proceed {
            return;
        }
        if previous {
            if let Err(error) = portable.go_back() {
                warn!("Could not go back to the previous version: {error}");
            }
        }
        request_relaunch();
        app.exit(0);
    })
}

/// Whether this is a portable build, which starts through its launcher again.
pub(crate) fn request_relaunch() -> bool {
    RELAUNCH.store(portable().is_some(), Ordering::SeqCst);
    portable().is_some()
}

/// The window-state plugin makes this folder on exit, also when its file is somewhere else.
pub(crate) fn remove_default_config_dir(app: &tauri::AppHandle) {
    if portable().is_some() {
        if let Ok(dir) = tauri::Manager::path(app).app_config_dir() {
            // Only ever removes an empty folder.
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Last in the exit handler, when the backend has stopped.
pub(crate) fn relaunch_if_requested() {
    if !RELAUNCH.swap(false, Ordering::SeqCst) {
        return;
    }
    if let Some(Err(error)) = portable().map(Portable::start_current) {
        warn!("Could not start Unsloth again: {error}");
    }
}

/// The opener plugin, which alone would start the browser with the cache and data folders of this app.
pub(crate) struct HostOpener<P>(pub(crate) P);

impl<R: tauri::Runtime, P: tauri::plugin::Plugin<R>> tauri::plugin::Plugin<R> for HostOpener<P> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn initialize(
        &mut self,
        app: &tauri::AppHandle<R>,
        config: serde_json::Value,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.0.initialize(app, config)
    }

    fn initialization_script(&self) -> Option<String> {
        self.0.initialization_script()
    }

    fn extend_api(&mut self, invoke: tauri::ipc::Invoke<R>) -> bool {
        if portable().is_none() || invoke.message.command() != "open_url" {
            return self.0.extend_api(invoke);
        }
        let url = match invoke.message.payload() {
            tauri::ipc::InvokeBody::Json(body) => body["url"].as_str().and_then(web_link),
            _ => None,
        };
        invoke.resolver.respond(match url {
            Some(url) => crate::process::open_detached(url.as_str())
                .map(|()| serde_json::Value::Null)
                .map_err(|error| error.to_string().into()),
            None => Err("This link cannot be opened".into()),
        });
        true
    }
}

/// What `capabilities/default.json` lets the opener plugin open.
fn web_link(url: &str) -> Option<url::Url> {
    url::Url::parse(url)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https" | "mailto"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn portable_folder() -> (tempfile::TempDir, PathBuf) {
        let folder = tempfile::tempdir().unwrap();
        for name in ["1.0-cuda", "2.0-cuda"] {
            let build = folder.path().join("app").join(name);
            fs::create_dir_all(build.join("desktop")).unwrap();
            fs::write(build.join("portable.json"), "{}").unwrap();
        }
        let exe = folder.path().join("app/2.0-cuda/desktop/unsloth-studio");
        (folder, exe)
    }

    #[test]
    fn a_build_is_found_from_its_executable() {
        let (folder, exe) = portable_folder();
        let found = find(&exe).unwrap();
        assert_eq!(found.root, folder.path());
        assert_eq!(found.studio_root(), folder.path().join("data/studio"));
        assert!(found.python().starts_with(folder.path().join("app/2.0-cuda/python")));
    }

    #[test]
    fn an_installed_app_is_not_portable() {
        let folder = tempfile::tempdir().unwrap();
        assert!(find(&folder.path().join("usr/bin/unsloth-studio")).is_none());
        // The marker alone is not enough: the data folder's place follows from the layout.
        fs::write(folder.path().join("portable.json"), "{}").unwrap();
        assert!(find(&folder.path().join("desktop/unsloth-studio")).is_none());
        assert!(portable().is_none());
    }

    #[test]
    fn a_copied_folder_has_its_own_lock_and_install_id() {
        let folders = [portable_folder(), portable_folder()];
        let [original, copy] = folders.each_ref().map(|(_, exe)| find(exe).unwrap());
        assert_ne!(original.identifier(), copy.identifier());
        assert_eq!(original.identifier(), find(&folders[0].1).unwrap().identifier());

        let state = serde_json::json!({ "root": original.root }).to_string();
        for (build, kept) in [(&original, true), (&copy, false)] {
            let id = build.studio_root().join("share/studio_install_id");
            fs::create_dir_all(id.parent().unwrap()).unwrap();
            fs::write(&id, "a").unwrap();
            build.drop_id_of_another_folder();
            assert!(id.exists(), "without a state there is nothing to compare");
            fs::write(build.root.join("data/portable-state.json"), &state).unwrap();
            build.drop_id_of_another_folder();
            assert_eq!(id.exists(), kept);
        }
    }

    #[test]
    fn going_back_swaps_the_two_versions() {
        let (folder, exe) = portable_folder();
        let build = find(&exe).unwrap();
        let versions = folder.path().join("app");
        fs::write(versions.join("current.txt"), "2.0-cuda\n").unwrap();
        assert!(build.previous().is_none());
        assert!(build.go_back().is_err());
        fs::write(versions.join("previous.txt"), "1.0-cuda\n").unwrap();
        build.go_back().unwrap();
        assert_eq!(build.named_build("current.txt"), Some(versions.join("1.0-cuda")));
        assert_eq!(build.named_build("previous.txt"), Some(versions.join("2.0-cuda")));
    }

    #[test]
    fn a_version_whose_folder_is_gone_is_not_offered() {
        let (folder, exe) = portable_folder();
        fs::write(folder.path().join("app/previous.txt"), "0.9-cuda\n").unwrap();
        assert!(find(&exe).unwrap().previous().is_none());
    }

    #[test]
    fn only_web_links_reach_the_browser_of_the_computer() {
        for url in ["https://unsloth.ai/docs", "http://a.example", "mailto:a@b.example"] {
            assert!(web_link(url).is_some(), "{url}");
        }
        for url in ["file:///etc/passwd", "/etc/passwd", "vscode://x", "--help", ""] {
            assert!(web_link(url).is_none(), "{url}");
        }
    }
}
