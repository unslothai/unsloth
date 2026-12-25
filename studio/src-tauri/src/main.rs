#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app_layout;
mod app_menu;
mod appimage_webkit;
mod browser_adblock;
mod browser_capture;
#[cfg(target_os = "macos")]
mod browser_context_downloads;
mod browser_downloads;
#[cfg(target_os = "macos")]
mod browser_layer;
#[cfg(target_os = "macos")]
mod browser_load_errors;
mod browser_open_with;
mod browser_proxy;
#[cfg(target_os = "linux")]
mod browser_linux;
mod browser_webview;
mod commands;
#[cfg(target_os = "linux")]
mod debian_update;
mod desktop_auth;
mod desktop_backend_owner;
mod desktop_port;
mod desktop_port_setting;
mod desktop_update_policy;
mod desktop_updater;
mod diagnostics;
mod elevated_file_picker;
#[cfg(target_os = "linux")]
mod gdk_refresh_rate;
mod gpu_rendering;
mod grammar;
mod install;
#[cfg(target_os = "linux")]
mod linux_speech;
mod install_watchdog;
mod keep_awake;
#[cfg(target_os = "linux")]
mod linux_gpu_supervisor;
#[cfg(target_os = "linux")]
mod linux_webkit;
mod long_paths;
mod loopback_http;
#[cfg(target_os = "macos")]
mod macos_event_guard;
#[cfg(target_os = "macos")]
mod macos_tray;
mod native_backend_lease;
mod native_clipboard;
mod native_file_dialogs;
mod native_intents;
mod native_path_policy;
mod native_vibrancy;
mod nvidia_video_memory;
mod preflight;
mod process;
mod process_identity;
mod renderer_recovery;
mod shell_path;
mod spellcheck_language;
mod staged_update;
mod studio_home;
mod tcp_listeners;
mod update;
mod voice_typing;
mod webview_permissions;
mod window_visibility;
#[cfg(windows)]
mod windows_error_boxes;
mod windows_job;
mod x11_threads;

use log::{info, warn};
use process::new_backend_state;
use simplelog::{
    CombinedLogger, Config, LevelFilter, SharedLogger, TermLogger, TerminalMode, WriteLogger,
};
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use tauri::menu::{MenuBuilder, MenuItem, MenuItemBuilder};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager};
use tauri_plugin_window_state::{AppHandleExt, StateFlags};

/// Serializes the exit paths that reap the backend (request_quit, the Unix signal listener,
/// RunEvent::Exit). Exactly one runs cleanup; the others block, so the process never exits mid-reap.
static TERMINATION_CLEANUP: Mutex<bool> = Mutex::new(false);

/// Supervisor control and native signals share the first-request state. A repeated native
/// signal must still force exit when cleanup began through the supervisor's control channel.
#[cfg(unix)]
static UNIX_TERMINATION_REQUESTED: AtomicBool = AtomicBool::new(false);
/// Whether a native signal already arrived. `pkill unsloth-studio` or a session stop signals the
/// supervisor and the app together, so the app's first native signal can land after the
/// supervisor's request: that is the same shutdown, not a repeat.
#[cfg(unix)]
static UNIX_NATIVE_TERMINATION_SEEN: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum NativeTermination {
    StartCleanup,
    JoinCleanup,
    ForceExit,
}

/// Only a second native signal forces exit; a first one after a supervisor request joins it.
#[cfg(unix)]
fn native_termination(native_seen: &AtomicBool, requested: &AtomicBool) -> NativeTermination {
    if native_seen.swap(true, Ordering::SeqCst) {
        NativeTermination::ForceExit
    } else if requested.swap(true, Ordering::SeqCst) {
        NativeTermination::JoinCleanup
    } else {
        NativeTermination::StartCleanup
    }
}

const IN_APP_RELAUNCH_MARKER_FILE: &str = "in-app-relaunch-v1";

const CLOSE_TO_TRAY_PREFERENCE_FILE: &str = "close-to-tray-v1";

/// Absent or unreadable = shown, so a hidden start never loses its only way back (see `.setup`).
const TRAY_ICON_VISIBLE_PREFERENCE_FILE: &str = "tray-icon-visible-v1";

const HIDE_FROM_DOCK_PREFERENCE_FILE: &str = "hide-from-dock-v1";

const TRAY_ID: &str = "main";

#[cfg(target_os = "macos")]
static TRAY_ICON_SHOWN: AtomicBool = AtomicBool::new(false);

/// The user's answer to "Run Unsloth at login", kept beside the OS entry rather than derived
/// from it. The Windows entry is one HKCU Run value that outside things delete without asking:
/// the NSIS uninstaller drops it on any non-update run (installer.nsi), and an antivirus
/// quarantine or a registry cleaner takes it the same way. Reading the setting back off the
/// registry alone, as this file used to, turns every one of those into a silent, permanent
/// "off" that the user only discovers the next morning.
const LAUNCH_AT_LOGIN_PREFERENCE_FILE: &str = "launch-at-login-v1";

struct CloseToTrayState(AtomicBool);

fn new_close_to_tray_state() -> CloseToTrayState {
    CloseToTrayState(AtomicBool::new(false))
}

/// Resolved once, at setup, where the marker is consumed, so no later caller can flip the answer.
static LAUNCHED_HIDDEN: OnceLock<bool> = OnceLock::new();

/// Marks the next start as an in-app relaunch, whose inherited `--hidden` is not a login start.
#[tauri::command]
fn mark_in_app_relaunch(app: tauri::AppHandle) -> Result<(), String> {
    if !argv_has_hidden_flag() {
        return Ok(());
    }
    let dir = in_app_relaunch_config_dir(&app)?;
    fs::create_dir_all(&dir).map_err(|error| {
        format!(
            "Failed to create app configuration directory {}: {error}",
            dir.display()
        )
    })?;
    write_in_app_relaunch_marker(&dir)
}

/// Undo the marker when its relaunch never happens, so an unrelated later start cannot consume it.
#[tauri::command]
fn clear_in_app_relaunch(app: tauri::AppHandle) -> Result<(), String> {
    let dir = in_app_relaunch_config_dir(&app)?;
    take_in_app_relaunch_marker(&dir);
    Ok(())
}

fn in_app_relaunch_config_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))
}

fn in_app_relaunch_marker_path(config_dir: &Path) -> PathBuf {
    config_dir.join(IN_APP_RELAUNCH_MARKER_FILE)
}

fn write_in_app_relaunch_marker(config_dir: &Path) -> Result<(), String> {
    let path = in_app_relaunch_marker_path(config_dir);
    fs::write(&path, b"relaunching\n").map_err(|error| {
        format!(
            "Failed to write in-app relaunch marker {}: {error}",
            path.display()
        )
    })
}

/// A failed removal can only show a would-be-hidden start, never the reverse.
fn take_in_app_relaunch_marker(config_dir: &Path) -> bool {
    let path = in_app_relaunch_marker_path(config_dir);
    if !path.exists() {
        return false;
    }
    if let Err(error) = fs::remove_file(&path) {
        warn!(
            "Could not remove the in-app relaunch marker {}: {error}",
            path.display()
        );
    }
    true
}

/// args_os, not args: args panics on non-Unicode argv.
fn argv_has_hidden_flag() -> bool {
    std::env::args_os().any(|arg| arg == *OsStr::new("--hidden"))
}

fn should_start_hidden(hidden: bool, relaunched: bool, tray_available: bool) -> bool {
    hidden && !relaunched && tray_available
}

fn resolve_launched_hidden(app: &tauri::AppHandle) -> bool {
    // Consume unconditionally, so a stale marker cannot outlive its relaunch.
    let relaunched = in_app_relaunch_config_dir(app)
        .map(|dir| take_in_app_relaunch_marker(&dir))
        .unwrap_or(false);
    // On Windows, NSIS relaunches the app and forwards the previous session's arguments.
    #[cfg(windows)]
    let relaunched =
        relaunched || std::env::args_os().any(|arg| arg == OsStr::new("--show-after-update"));
    let hidden = argv_has_hidden_flag();
    let start_hidden = should_start_hidden(hidden, relaunched, appimage_webkit::tray_available());
    // The marker is gone now, so a GPU crash before the window reports in must not relaunch
    // hidden.
    #[cfg(target_os = "linux")]
    if hidden && !start_hidden {
        linux_gpu_supervisor::note_window_will_show();
    }
    start_hidden
}

#[tauri::command]
fn was_launched_hidden(app: tauri::AppHandle) -> bool {
    *LAUNCHED_HIDDEN.get_or_init(|| resolve_launched_hidden(&app))
}

#[tauri::command]
fn reveal_main_window(app: tauri::AppHandle) {
    show_main_window(&app);
}

fn close_to_tray_preference_path(config_dir: &Path) -> PathBuf {
    config_dir.join(CLOSE_TO_TRAY_PREFERENCE_FILE)
}

fn read_close_to_tray_preference(config_dir: &Path) -> bool {
    let path = close_to_tray_preference_path(config_dir);
    match fs::read_to_string(&path) {
        Ok(value) => match value.trim().parse::<bool>() {
            Ok(enabled) => enabled,
            Err(error) => {
                warn!(
                    "Ignoring invalid close-to-tray preference {}: {error}",
                    path.display()
                );
                false
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            warn!(
                "Could not read close-to-tray preference {}: {error}",
                path.display()
            );
            false
        }
    }
}

fn write_close_to_tray_preference(config_dir: &Path, enabled: bool) -> Result<(), String> {
    fs::create_dir_all(config_dir).map_err(|error| {
        format!(
            "Failed to create app configuration directory {}: {error}",
            config_dir.display()
        )
    })?;
    let path = close_to_tray_preference_path(config_dir);
    fs::write(&path, format!("{enabled}\n")).map_err(|error| {
        format!(
            "Failed to save close-to-tray preference {}: {error}",
            path.display()
        )
    })
}

fn tray_icon_visible_preference_path(config_dir: &Path) -> PathBuf {
    config_dir.join(TRAY_ICON_VISIBLE_PREFERENCE_FILE)
}

fn read_tray_icon_visible_preference(config_dir: &Path) -> bool {
    let path = tray_icon_visible_preference_path(config_dir);
    match fs::read_to_string(&path) {
        Ok(value) => match value.trim().parse::<bool>() {
            Ok(visible) => visible,
            Err(error) => {
                warn!(
                    "Ignoring invalid tray icon visibility preference {}: {error}",
                    path.display()
                );
                true
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(error) => {
            warn!(
                "Could not read tray icon visibility preference {}: {error}",
                path.display()
            );
            true
        }
    }
}

fn write_tray_icon_visible_preference(config_dir: &Path, visible: bool) -> Result<(), String> {
    fs::create_dir_all(config_dir).map_err(|error| {
        format!(
            "Failed to create app configuration directory {}: {error}",
            config_dir.display()
        )
    })?;
    let path = tray_icon_visible_preference_path(config_dir);
    fs::write(&path, format!("{visible}\n")).map_err(|error| {
        format!(
            "Failed to save tray icon visibility preference {}: {error}",
            path.display()
        )
    })
}

fn stored_tray_icon_visible_preference(app: &tauri::AppHandle) -> bool {
    app.path()
        .app_config_dir()
        .map(|dir| read_tray_icon_visible_preference(&dir))
        .unwrap_or_else(|error| {
            warn!("Could not determine app configuration directory: {error}");
            true
        })
}

fn hide_from_dock_preference_path(config_dir: &Path) -> PathBuf {
    config_dir.join(HIDE_FROM_DOCK_PREFERENCE_FILE)
}

fn read_hide_from_dock_preference(config_dir: &Path) -> bool {
    let path = hide_from_dock_preference_path(config_dir);
    match fs::read_to_string(&path) {
        Ok(value) => value.trim().parse::<bool>().unwrap_or_else(|error| {
            warn!(
                "Ignoring invalid hide-from-Dock preference {}: {error}",
                path.display()
            );
            false
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            warn!(
                "Could not read hide-from-Dock preference {}: {error}",
                path.display()
            );
            false
        }
    }
}

fn write_hide_from_dock_preference(config_dir: &Path, enabled: bool) -> Result<(), String> {
    fs::create_dir_all(config_dir).map_err(|error| {
        format!(
            "Failed to create app configuration directory {}: {error}",
            config_dir.display()
        )
    })?;
    let path = hide_from_dock_preference_path(config_dir);
    fs::write(&path, format!("{enabled}\n")).map_err(|error| {
        format!(
            "Failed to save hide-from-Dock preference {}: {error}",
            path.display()
        )
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn hide_dock_icon_with_window(hide_from_dock: bool, tray_icon_visible: bool) -> bool {
    hide_from_dock && tray_icon_visible
}

#[cfg(target_os = "macos")]
fn should_hide_dock_icon_with_window(app: &tauri::AppHandle) -> bool {
    let hide_from_dock = app
        .path()
        .app_config_dir()
        .map(|dir| read_hide_from_dock_preference(&dir))
        .unwrap_or(false);
    hide_dock_icon_with_window(hide_from_dock, TRAY_ICON_SHOWN.load(Ordering::SeqCst))
}

#[tauri::command]
fn get_hide_from_dock(app: tauri::AppHandle) -> Result<Option<bool>, String> {
    if !cfg!(target_os = "macos") {
        return Ok(None);
    }
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))?;
    Ok(Some(read_hide_from_dock_preference(&config_dir)))
}

#[tauri::command]
fn set_hide_from_dock(app: tauri::AppHandle, enabled: bool) -> Result<bool, String> {
    if !cfg!(target_os = "macos") {
        return Err("Hiding from the Dock is only available on macOS".to_string());
    }
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))?;
    write_hide_from_dock_preference(&config_dir, enabled)?;
    Ok(enabled)
}

fn launch_at_login_preference_path(config_dir: &Path) -> PathBuf {
    config_dir.join(LAUNCH_AT_LOGIN_PREFERENCE_FILE)
}

/// None is not false: with no record, inventing one could enable autostart nobody asked for.
fn read_launch_at_login_preference(config_dir: &Path) -> Option<bool> {
    let path = launch_at_login_preference_path(config_dir);
    match fs::read_to_string(&path) {
        Ok(value) => match value.trim().parse::<bool>() {
            Ok(enabled) => Some(enabled),
            Err(error) => {
                warn!(
                    "Ignoring invalid launch-at-login preference {}: {error}",
                    path.display()
                );
                None
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            warn!(
                "Could not read launch-at-login preference {}: {error}",
                path.display()
            );
            None
        }
    }
}

fn write_launch_at_login_preference(config_dir: &Path, enabled: bool) -> Result<(), String> {
    fs::create_dir_all(config_dir).map_err(|error| {
        format!(
            "Failed to create app configuration directory {}: {error}",
            config_dir.display()
        )
    })?;
    let path = launch_at_login_preference_path(config_dir);
    fs::write(&path, format!("{enabled}\n")).map_err(|error| {
        format!(
            "Failed to save launch-at-login preference {}: {error}",
            path.display()
        )
    })
}

/// A failed write must not fail the toggle: the OS entry is already written.
fn store_launch_at_login_preference(app: &tauri::AppHandle, enabled: bool) {
    match app.path().app_config_dir() {
        Ok(dir) => {
            if let Err(error) = write_launch_at_login_preference(&dir, enabled) {
                warn!("Could not record the launch-at-login preference: {error}");
            }
        }
        Err(error) => warn!("Could not determine app configuration directory: {error}"),
    }
}

fn stored_launch_at_login_preference(app: &tauri::AppHandle) -> Option<bool> {
    app.path()
        .app_config_dir()
        .ok()
        .and_then(|dir| read_launch_at_login_preference(&dir))
}

fn close_to_tray_available() -> bool {
    cfg!(any(target_os = "windows", target_os = "linux")) && appimage_webkit::tray_available()
}

fn initialize_close_to_tray(app: &tauri::AppHandle) {
    if !close_to_tray_available() {
        return;
    }
    let enabled = app
        .path()
        .app_config_dir()
        .map(|dir| read_close_to_tray_preference(&dir))
        .unwrap_or_else(|error| {
            warn!("Could not determine app configuration directory: {error}");
            false
        });
    app.state::<CloseToTrayState>()
        .0
        .store(enabled, Ordering::SeqCst);
}

#[tauri::command]
fn get_close_to_tray(state: tauri::State<'_, CloseToTrayState>) -> Option<bool> {
    close_to_tray_available().then(|| state.0.load(Ordering::SeqCst))
}

#[tauri::command]
fn set_close_to_tray(
    app: tauri::AppHandle,
    state: tauri::State<'_, CloseToTrayState>,
    enabled: bool,
) -> Result<bool, String> {
    if !close_to_tray_available() {
        return Err("Close to system tray is unavailable on this system".to_string());
    }
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))?;
    write_close_to_tray_preference(&config_dir, enabled)?;
    state.0.store(enabled, Ordering::SeqCst);
    Ok(enabled)
}

#[tauri::command]
fn get_tray_icon_visible(app: tauri::AppHandle) -> Option<bool> {
    cfg!(target_os = "macos").then(|| stored_tray_icon_visible_preference(&app))
}

/// tray-icon rebuilds the status item on show, so the appearance observer must follow it.
fn apply_tray_icon_visible(tray: &tauri::tray::TrayIcon, visible: bool) -> tauri::Result<()> {
    tray.set_visible(visible)?;
    #[cfg(target_os = "macos")]
    TRAY_ICON_SHOWN.store(visible, Ordering::SeqCst);
    #[cfg(target_os = "macos")]
    if visible {
        if let Err(error) = macos_tray::install_appearance_observer(tray) {
            // The template icon remains visible and adaptive if native observation is unavailable.
            warn!("Could not install the macOS tray appearance observer: {error}");
        }
    } else {
        macos_tray::remove_appearance_observer();
    }
    Ok(())
}

#[tauri::command]
fn set_tray_icon_visible(app: tauri::AppHandle, enabled: bool) -> Result<bool, String> {
    if !cfg!(target_os = "macos") {
        return Err("The menu bar icon is only configurable on macOS".to_string());
    }
    let tray = app
        .tray_by_id(TRAY_ID)
        .ok_or_else(|| "Menu bar icon is not available".to_string())?;
    let previous = stored_tray_icon_visible_preference(&app);
    apply_tray_icon_visible(&tray, enabled)
        .map_err(|error| format!("Could not update the menu bar icon: {error}"))?;
    #[cfg(target_os = "macos")]
    if !enabled {
        let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    }
    let persisted = app
        .path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))
        .and_then(|config_dir| write_tray_icon_visible_preference(&config_dir, enabled));
    if let Err(error) = persisted {
        // Keep the icon matching the preference the next launch will read.
        if let Err(restore_error) = apply_tray_icon_visible(&tray, previous) {
            warn!("Could not restore the previous menu bar icon visibility: {restore_error}");
        }
        return Err(error);
    }
    Ok(enabled)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MainWindowCloseAction {
    Hide,
    Quit,
}

fn main_window_close_action(close_to_tray: bool) -> MainWindowCloseAction {
    if cfg!(target_os = "macos")
        || (cfg!(any(target_os = "windows", target_os = "linux")) && close_to_tray)
    {
        MainWindowCloseAction::Hide
    } else {
        MainWindowCloseAction::Quit
    }
}

/// Passed to the app by every login entry; `--hidden` keeps it in the tray.
const AUTOSTART_ARGS: &[&str] = &["--hidden"];

/// The autostart state as the OS records it.
///
/// On Windows this reads the two keys itself rather than calling `is_enabled`, which folds them
/// together through the trailing-bytes rule above and so reports a re-enabled entry as off.
fn autostart_enabled(app: &tauri::AppHandle) -> Result<bool, String> {
    // is_enabled only checks the entry file exists, so a DE-disabled entry would read as on.
    if cfg!(target_os = "linux") && linux_autostart_disabled(app) {
        return Ok(false);
    }
    #[cfg(windows)]
    {
        // An unreadable Run key reads as present and disabled, which restores nothing.
        let (present, disabled) = windows_autostart_entry_state(app);
        Ok(present && !disabled)
    }
    #[cfg(not(windows))]
    {
        use tauri_plugin_autostart::ManagerExt;
        app.autolaunch()
            .is_enabled()
            .map_err(|error| error.to_string())
    }
}

#[tauri::command]
fn get_launch_at_login(app: tauri::AppHandle) -> Result<bool, String> {
    autostart_enabled(&app)
}

/// auto-launch 0.6 defaults to `Dynamic`, which writes HKLM when elevated (every account starts
/// it, and the HKCU-only readers here miss it); `CurrentUser` keeps 0.5's HKCU behaviour.
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_autostart_builder(name: &str, exe: &str) -> auto_launch::AutoLaunchBuilder {
    let mut builder = auto_launch::AutoLaunchBuilder::new();
    builder
        .set_app_name(name)
        .set_app_path(exe)
        .set_args(AUTOSTART_ARGS)
        .set_windows_enable_mode(auto_launch::WindowsEnableMode::CurrentUser);
    builder
}

/// disable() first clears a value an older elevated build left in HKLM (a second copy at login).
#[cfg(windows)]
fn enable_windows_autostart(name: &str, exe: &str) -> Result<(), String> {
    windows_autostart_builder(name, exe)
        .build()
        .and_then(|launcher| {
            let _ = launcher.disable();
            launcher.enable()
        })
        .map_err(|error| error.to_string())
}

/// The plugin sets no Windows mode, so Windows enables via `windows_autostart_builder`; disable
/// stays on the plugin, which clears both hives.
fn enable_autostart_entry(app: &tauri::AppHandle) -> Result<(), String> {
    #[cfg(windows)]
    {
        let exe = std::env::current_exe().map_err(|error| error.to_string())?;
        enable_windows_autostart(&app.package_info().name, &exe.display().to_string())
    }
    #[cfg(not(windows))]
    {
        use tauri_plugin_autostart::ManagerExt;
        app.autolaunch()
            .enable()
            .map_err(|error| error.to_string())
    }
}

#[tauri::command]
fn set_launch_at_login(app: tauri::AppHandle, enabled: bool) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    if enabled {
        enable_autostart_entry(&app)?;
    } else {
        app.autolaunch()
            .disable()
            .map_err(|error| error.to_string())?;
    }
    if enabled {
        harden_autostart_entry(&app);
    }
    // After the OS write, on both arms: a stored `false` stops the restore from fighting the user.
    store_launch_at_login_preference(&app, enabled);
    autostart_enabled(&app)
}

fn harden_autostart_entry(app: &tauri::AppHandle) {
    if cfg!(target_os = "linux") {
        guard_linux_autostart_entry(app);
    }
    #[cfg(windows)]
    quote_windows_run_value(app);
    #[cfg(target_os = "macos")]
    rewrite_macos_launch_agent(app);
}

/// auto-launch writes the Run value unquoted, so a spaced path resolves to the wrong executable.
/// None when already quoted.
#[cfg_attr(not(windows), allow(dead_code))]
fn quoted_windows_run_command(value: &str) -> Option<String> {
    if value.starts_with('"') {
        return None;
    }
    let (path, args) = match value.strip_suffix(" --hidden") {
        Some(path) => (path, " --hidden"),
        None => (value, ""),
    };
    Some(format!("\"{path}\"{args}"))
}

#[cfg(windows)]
fn quote_windows_run_value(app: &tauri::AppHandle) {
    use winreg::enums::{HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE};
    use winreg::RegKey;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let Ok(run) = hkcu.open_subkey_with_flags(
        r"Software\Microsoft\Windows\CurrentVersion\Run",
        KEY_QUERY_VALUE | KEY_SET_VALUE,
    ) else {
        return;
    };
    let name = &app.package_info().name;
    let Ok(value) = run.get_value::<String, _>(name) else {
        return;
    };
    if let Some(quoted) = quoted_windows_run_command(&value) {
        let _ = run.set_value(name, &quoted);
    }
}

/// StartupApproved state is the FIRST byte: 02 enabled, 03 disabled, 06 re-enabled. Reading the
/// trailing timestamp bytes (as auto-launch does) misreads re-enabled entries. Absent means enabled.
#[cfg_attr(not(windows), allow(dead_code))]
fn startup_approved_disabled(bytes: &[u8]) -> bool {
    match bytes.first() {
        Some(0x02) | Some(0x06) | None => false,
        Some(_) => true,
    }
}

/// Restore a *deleted* entry, never a disabled one: disabling is a user decision, while no
/// Windows UI deletes the Run value.
#[cfg_attr(not(windows), allow(dead_code))]
fn should_restore_autostart_entry(
    stored: Option<bool>,
    entry_present: bool,
    disabled: bool,
) -> bool {
    stored == Some(true) && !entry_present && !disabled
}

/// Unreadable registry reads as present and disabled, which restores nothing.
#[cfg(windows)]
fn windows_autostart_entry_state(app: &tauri::AppHandle) -> (bool, bool) {
    use winreg::enums::{HKEY_CURRENT_USER, KEY_QUERY_VALUE};
    use winreg::RegKey;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let name = &app.package_info().name;
    let Ok(run) = hkcu.open_subkey_with_flags(
        r"Software\Microsoft\Windows\CurrentVersion\Run",
        KEY_QUERY_VALUE,
    ) else {
        return (true, true);
    };
    let present = run.get_value::<String, _>(name).is_ok();
    let disabled = hkcu
        .open_subkey_with_flags(
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run",
            KEY_QUERY_VALUE,
        )
        .ok()
        .and_then(|approved| approved.get_raw_value(name).ok())
        .is_some_and(|value| startup_approved_disabled(&value.bytes));
    (present, disabled)
}

/// Windows only: macOS and GNOME delete the login item as the user's off switch.
fn restore_missing_autostart_entry(app: &tauri::AppHandle) -> bool {
    #[cfg(windows)]
    {
        let (present, disabled) = windows_autostart_entry_state(app);
        let restore = should_restore_autostart_entry(
            stored_launch_at_login_preference(app),
            present,
            disabled,
        );
        if restore {
            info!(
                "The \"Run Unsloth at login\" entry is gone but was last set to on; restoring it."
            );
        }
        restore
    }
    #[cfg(not(windows))]
    {
        let _ = app;
        false
    }
}

/// Exec is whitespace-delimited: quote paths with reserved characters, escape `"`, `` ` ``, `$`, `\`,
/// and always double a literal `%`.
fn exec_quoted(binary: &str) -> String {
    let binary = binary.replace('%', "%%");
    const RESERVED: &str = " \t\n\"'\\><~|&;$*?#()`";
    if !binary.chars().any(|c| RESERVED.contains(c)) {
        return binary;
    }
    let mut quoted = String::with_capacity(binary.len() + 2);
    quoted.push('"');
    for c in binary.chars() {
        // The string rule runs before the quoting rule, so the escaping backslash is itself escaped.
        match c {
            '"' | '`' | '$' => {
                quoted.push_str("\\\\");
                quoted.push(c);
            }
            '\\' => quoted.push_str("\\\\\\\\"),
            _ => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

/// TryExec lets launchers skip the entry once the install is removed. TryExec stays unquoted.
fn hardened_autostart_entry(entry: &str) -> Option<String> {
    if entry.lines().any(|line| line.starts_with("TryExec=")) {
        return None;
    }
    let exec = entry.lines().find_map(|line| line.strip_prefix("Exec="))?;
    let (binary, args) = match exec.strip_suffix(" --hidden") {
        Some(binary) => (binary, " --hidden"),
        None => (exec, ""),
    };
    let hardened = entry
        .lines()
        .map(|line| {
            if line.starts_with("Exec=") {
                format!("Exec={}{}", exec_quoted(binary), args)
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    // TryExec skips the quoting rule but is still a string, so backslashes still escape.
    Some(format!(
        "{hardened}\nTryExec={}",
        binary.replace('\\', "\\\\")
    ))
}

fn linux_autostart_entry_path(app: &tauri::AppHandle) -> Option<std::path::PathBuf> {
    // auto-launch hardcodes ~/.config regardless of XDG_CONFIG_HOME; mirror it.
    Some(
        dirs::home_dir()?
            .join(".config")
            .join("autostart")
            .join(format!("{}.desktop", app.package_info().name)),
    )
}

/// DE startup UIs disable an entry via Hidden=true or X-GNOME-Autostart-enabled=false, not deletion.
fn autostart_entry_disabled(entry: &str) -> bool {
    entry.lines().any(|line| {
        matches!(
            line.trim(),
            "Hidden=true" | "X-GNOME-Autostart-enabled=false"
        )
    })
}

fn linux_autostart_disabled(app: &tauri::AppHandle) -> bool {
    linux_autostart_entry_path(app)
        .and_then(|path| fs::read_to_string(path).ok())
        .is_some_and(|entry| autostart_entry_disabled(&entry))
}

fn guard_linux_autostart_entry(app: &tauri::AppHandle) {
    let Some(path) = linux_autostart_entry_path(app) else {
        return;
    };
    let Ok(entry) = fs::read_to_string(&path) else {
        return;
    };
    if let Some(hardened) = hardened_autostart_entry(&entry) {
        let _ = fs::write(&path, hardened);
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn xml_escaped(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The plugin's template interpolates the path unescaped, so & or < breaks the LaunchAgent.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn macos_launch_agent_plist(label: &str, binary: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n  \
         <key>Label</key>\n  \
         <string>{}</string>\n  \
         <key>ProgramArguments</key>\n  \
         <array>\n    \
         <string>{}</string>\n    \
         <string>--hidden</string>\n  \
         </array>\n  \
         <key>RunAtLoad</key>\n  \
         <true/>\n\
         </dict>\n\
         </plist>",
        xml_escaped(label),
        xml_escaped(binary),
    )
}

#[cfg(target_os = "macos")]
fn rewrite_macos_launch_agent(app: &tauri::AppHandle) {
    let Some(home_dir) = dirs::home_dir() else {
        return;
    };
    let name = &app.package_info().name;
    let path = home_dir
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{name}.plist"));
    if !path.exists() {
        return;
    }
    let Ok(binary) = std::env::current_exe() else {
        return;
    };
    let plist = macos_launch_agent_plist(name, &binary.display().to_string());
    let _ = fs::write(&path, plist);
}

/// A moved AppImage leaves a stale path `is_enabled` still accepts, so repoint on every startup.
fn reconcile_autostart_entry(app: &tauri::AppHandle) {
    // A dev run would repoint the entry at target/debug.
    if cfg!(debug_assertions) {
        return;
    }
    // enable() would rewrite the file without the user's DE-set disabled marker.
    if cfg!(target_os = "linux") && linux_autostart_disabled(app) {
        return;
    }
    if autostart_enabled(app).unwrap_or(false) {
        // Adopt an entry made before this install kept a record, so its deletion can be undone.
        if stored_launch_at_login_preference(app).is_none() {
            store_launch_at_login_preference(app, true);
        }
    } else if !restore_missing_autostart_entry(app) {
        return;
    }
    if enable_autostart_entry(app).is_ok() {
        harden_autostart_entry(app);
    }
}

#[tauri::command]
fn has_saved_window_state(app: tauri::AppHandle) -> bool {
    let Ok(dir) = app.path().app_config_dir() else {
        return false;
    };
    dir.join(app.filename()).is_file()
}

/// Rotates `tauri.log` at 5 MiB while the app runs, not only at launch. Rotation closes the
/// handle before renaming, which Windows requires.
struct RotatingLogFile {
    path: PathBuf,
    rotated_path: PathBuf,
    max_bytes: u64,
    file: Option<fs::File>,
    written: u64,
}

impl RotatingLogFile {
    fn open(
        path: PathBuf,
        rotated_path: PathBuf,
        max_bytes: u64,
    ) -> std::io::Result<RotatingLogFile> {
        let mut rotating = RotatingLogFile {
            path,
            rotated_path,
            max_bytes,
            file: None,
            written: 0,
        };
        rotating.reopen()?;
        Ok(rotating)
    }

    fn reopen(&mut self) -> std::io::Result<()> {
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        // An already-oversized file rotates on its first write.
        self.written = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        self.file = Some(file);
        Ok(())
    }

    /// Best effort: if reopening fails, drop lines rather than crash.
    fn rotate(&mut self) {
        self.file = None;
        let _ = fs::remove_file(&self.rotated_path);
        let _ = fs::rename(&self.path, &self.rotated_path);
        if self.reopen().is_err() {
            self.file = None;
            self.written = 0;
        }
    }
}

impl Write for RotatingLogFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.written >= self.max_bytes {
            self.rotate();
        }
        match self.file.as_mut() {
            Some(file) => {
                let written = file.write(buf)?;
                self.written += written as u64;
                Ok(written)
            }
            // No usable handle: report the bytes as taken so the logger does not spin.
            None => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.file.as_mut() {
            Some(file) => file.flush(),
            None => Ok(()),
        }
    }
}

fn tauri_log_dir() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    Some(
        studio_home::chosen_root_for_home(&home)
            .filter(|root| root.is_dir())
            .unwrap_or_else(|| studio_home::default_root_for_home(&home)),
    )
}

#[cfg(target_os = "linux")]
fn tauri_log_path() -> Option<PathBuf> {
    tauri_log_dir().map(|dir| dir.join("tauri.log"))
}

/// The supervisor parent has no logger (it never runs setup_logging), so it appends directly.
#[cfg(target_os = "linux")]
fn append_supervisor_log(path: Option<&Path>, line: &str) {
    eprintln!("[gpu-supervisor] {line}");
    if let Some(path) = path {
        if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "[gpu-supervisor] {line}");
        }
    }
}

fn setup_logging() {
    let mut loggers: Vec<Box<dyn SharedLogger>> = vec![];

    loggers.push(TermLogger::new(
        LevelFilter::Info,
        Config::default(),
        TerminalMode::Stderr,
        simplelog::ColorChoice::Auto,
    ));

    // Try to set up file logging to ~/.unsloth/studio/tauri.log (a chosen root once it exists).
    if let Some(log_dir) = tauri_log_dir() {
        if fs::create_dir_all(&log_dir).is_ok() {
            let log_path = log_dir.join("tauri.log");
            let rotated_path = log_dir.join("tauri.log.1");
            let max_log_bytes = 5 * 1024 * 1024;
            if let Ok(file) = RotatingLogFile::open(log_path.clone(), rotated_path, max_log_bytes) {
                loggers.push(WriteLogger::new(LevelFilter::Info, Config::default(), file));
                let _ = PANIC_LOG_PATH.set(log_path);
            }
        }
    }

    if !loggers.is_empty() {
        let _ = CombinedLogger::init(loggers);
    }
}

static PANIC_LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Own file handle, not `log`: a panic raised inside the logger's lock would deadlock.
fn log_panics() {
    static PANICS: AtomicU64 = AtomicU64::new(0);
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if let Some(path) = PANIC_LOG_PATH.get() {
            // Symbolizing is slow, so only the first few panics get a backtrace.
            let backtrace = if PANICS.fetch_add(1, Ordering::Relaxed) < 4 {
                format!("\n{}", std::backtrace::Backtrace::force_capture())
            } else {
                String::new()
            };
            let now = time::OffsetDateTime::now_utc();
            let thread = std::thread::current();
            if let Ok(mut file) = fs::OpenOptions::new().append(true).open(path) {
                let _ = writeln!(
                    file,
                    "{:02}:{:02}:{:02} [ERROR] thread '{}' {info}{backtrace}",
                    now.hour(),
                    now.minute(),
                    now.second(),
                    thread.name().unwrap_or("<unnamed>"),
                );
            }
        }
        default_hook(info);
    }));
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn setup_custom_titlebar(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    window.set_decorations(false)?;
    Ok(())
}

// tao reapplies `resizable: false` on the first configure, wiping setResizable calls made while hidden.
#[cfg(target_os = "linux")]
fn keep_resizable_across_first_configure(
    app: &tauri::App,
) -> Result<(), Box<dyn std::error::Error>> {
    use gtk::prelude::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let gtk_window = window.gtk_window()?;
    let requested: Rc<Cell<Option<bool>>> = Rc::default();
    let handlers: Rc<RefCell<Vec<glib::SignalHandlerId>>> = Rc::default();

    let seen = requested.clone();
    // "event" fires before tao's configure handler; unrealized configures skip it, so refresh each time.
    let before = gtk_window.connect_event(move |window, event| {
        if event.event_type() == gdk::EventType::Configure {
            seen.set(Some(window.is_resizable()));
        }
        glib::Propagation::Proceed
    });
    let owned = handlers.clone();
    let after = gtk_window.connect_configure_event(move |window, _| {
        if let Some(resizable) = requested.take() {
            window.set_resizable(resizable);
            for id in owned.borrow_mut().drain(..) {
                window.disconnect(id);
            }
        }
        false
    });
    handlers.borrow_mut().extend([before, after]);
    Ok(())
}

// WebKitGTK disables media streams and denies unhandled permission requests by default, which
// breaks dictation. Allow only user-media requests; every other kind keeps the default deny.
// It also ships with spell checking off and no dictionary loaded (wry turns neither on), so the
// DOM spellcheck attribute behind Settings > Spell check did nothing on Linux.
#[cfg(target_os = "linux")]
fn setup_linux_media_permissions(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use webkit2gtk::{
        glib::Cast, PermissionRequestExt, SettingsExt, UserMediaPermissionRequest, WebContextExt,
        WebViewExt,
    };

    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    let handle = app.handle().clone();
    // Runs synchronously here (setup is on the main thread), before any command is served.
    window.with_webview(move |webview| {
        let webview = webview.inner();
        if let Some(settings) = webview.settings() {
            settings.set_enable_media_stream(true);
            let policy_never = matches!(
                settings.hardware_acceleration_policy(),
                webkit2gtk::HardwareAccelerationPolicy::Never
            );
            // Not compositing paints on the CPU, also when WebKit turned it off itself (no variable).
            let launch = handle.state::<gpu_rendering::LaunchState>();
            // 2.54+ keeps the policy at ALWAYS when only the variable turns compositing off (#23920).
            if !linux_webkit::smooth_scrolling_enabled(policy_never) {
                settings.set_enable_smooth_scrolling(false);
                launch.note_compositing_off();
            }
            if policy_never && launch.note_cpu_painting() {
                info!("GPU rendering: WebKitGTK is not compositing; cpu_painting=true");
            }
        }
        // Process-wide in WebKit. An empty list = the locale's dictionary, else the first one
        // installed; deferred because loading it blocks ~40 ms. Not on a bundled AppImage: its
        // libenchant would load the host's ABI-incompatible provider plugins.
        let bundled = crate::appimage_webkit::bundled_runtime(|name| std::env::var_os(name));
        if let Some(context) = webview.context().filter(|_| !bundled) {
            context.set_spell_checking_enabled(true);
            let languages = spellcheck_language::webkit_languages(
                handle
                    .state::<spellcheck_language::LaunchState>()
                    .language
                    .as_deref(),
            );
            glib::idle_add_local_once(move || {
                let languages: Vec<&str> = languages.iter().map(String::as_str).collect();
                context.set_spell_checking_languages(&languages);
            });
        }
        webview.connect_permission_request(|_webview, request| {
            match request.downcast_ref::<UserMediaPermissionRequest>() {
                Some(request) => {
                    request.allow();
                    true
                }
                None => false,
            }
        });
    })?;
    Ok(())
}

// Compile in both Windows profiles so dependency skew fails in CI.
#[cfg(windows)]
#[cfg_attr(debug_assertions, allow(dead_code))]
fn setup_windows_browser_guards(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use webview2_com::Microsoft::Web::WebView2::Win32::{
        ICoreWebView2Controller, ICoreWebView2_11, COREWEBVIEW2_CONTEXT_MENU_TARGET_KIND,
        COREWEBVIEW2_CONTEXT_MENU_TARGET_KIND_PAGE,
    };
    use webview2_com::{AcceleratorKeyPressedEventHandler, ContextMenuRequestedEventHandler};
    use windows_core::Interface;
    use windows_core::BOOL;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyState, VK_CONTROL, VK_F5, VK_MENU, VK_R, VK_SHIFT,
    };

    let window = app.get_webview_window("main").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "main window not found")
    })?;
    window.with_webview(|webview| unsafe {
        // Keep the menus and non-refresh accelerators the WebView2 settings would disable together.
        // The explicit type makes dependency version mismatches fail here.
        let controller: ICoreWebView2Controller = webview.controller();
        let accelerator_handler =
            AcceleratorKeyPressedEventHandler::create(Box::new(move |_, event_args| {
                let Some(event_args) = event_args else {
                    return Ok(());
                };
                let mut virtual_key = 0;
                event_args.VirtualKey(&mut virtual_key)?;
                let control_down = GetKeyState(i32::from(VK_CONTROL)) < 0;
                // AltGr reports as Ctrl+Alt, so never treat it as Ctrl+R.
                let alt_down = GetKeyState(i32::from(VK_MENU)) < 0;
                // Preserve Ctrl+Shift+R as recovery from a broken renderer.
                let shift_down = GetKeyState(i32::from(VK_SHIFT)) < 0;
                if virtual_key == u32::from(VK_F5)
                    || (virtual_key == u32::from(VK_R) && control_down && !alt_down && !shift_down)
                {
                    event_args.SetHandled(true)?;
                }
                Ok(())
            }));
        let mut accelerator_token = 0;
        if let Err(error) =
            controller.add_AcceleratorKeyPressed(&accelerator_handler, &mut accelerator_token)
        {
            warn!("Could not block Windows refresh shortcuts: {error}");
        }

        let core_webview = match controller.CoreWebView2() {
            Ok(core_webview) => core_webview,
            Err(error) => {
                warn!("Could not access the Windows WebView: {error}");
                return;
            }
        };
        let core_webview11 = match core_webview.cast::<ICoreWebView2_11>() {
            Ok(core_webview11) => core_webview11,
            Err(error) => {
                warn!("Could not customize the Windows context menu: {error}");
                return;
            }
        };
        let context_menu_handler =
            ContextMenuRequestedEventHandler::create(Box::new(move |_, event_args| {
                let Some(event_args) = event_args else {
                    return Ok(());
                };
                let target = event_args.ContextMenuTarget()?;
                let mut kind = COREWEBVIEW2_CONTEXT_MENU_TARGET_KIND::default();
                let mut is_editable = BOOL::default();
                let mut has_link_uri = BOOL::default();
                let mut has_selection = BOOL::default();
                target.Kind(&mut kind)?;
                target.IsEditable(&mut is_editable)?;
                target.HasLinkUri(&mut has_link_uri)?;
                target.HasSelection(&mut has_selection)?;
                // Suppress only bare-page browser commands; keep media, selection, editable and link menus.
                let is_bare_page = kind == COREWEBVIEW2_CONTEXT_MENU_TARGET_KIND_PAGE
                    && !is_editable.as_bool()
                    && !has_link_uri.as_bool()
                    && !has_selection.as_bool();
                if is_bare_page {
                    event_args.SetHandled(true)?;
                }
                Ok(())
            }));
        let mut context_menu_token = 0;
        if let Err(error) =
            core_webview11.add_ContextMenuRequested(&context_menu_handler, &mut context_menu_token)
        {
            warn!("Could not filter the Windows context menu: {error}");
        }
    })?;
    Ok(())
}

/// A Tauri quit never fires beforeunload, so the frontend mirrors quit protection here.
pub type TrainingActivityState = std::sync::Arc<std::sync::Mutex<bool>>;

fn new_training_activity_state() -> TrainingActivityState {
    std::sync::Arc::new(std::sync::Mutex::new(false))
}

#[tauri::command]
fn set_training_active(state: tauri::State<'_, TrainingActivityState>, active: bool) {
    if let Ok(mut running) = state.lock() {
        *running = active;
    }
}

fn training_is_active(app: &tauri::AppHandle) -> bool {
    let Some(state) = app.try_state::<TrainingActivityState>() else {
        return false;
    };
    state.lock().map(|running| *running).unwrap_or(false)
}

fn install_is_active(app: &tauri::AppHandle) -> bool {
    let Some(state) = app.try_state::<install::InstallState>() else {
        return false;
    };
    install::is_install_running(&state)
}

/// Called only from the shared confirmation sequence below.
fn confirm_quit_during_training(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    if !training_is_active(app) {
        return true;
    }
    app.dialog()
        .message(
            "Training is starting or still running. Quitting now can stop the \
             run and lose progress since the last checkpoint.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Training in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep training".to_string(),
        ))
        .blocking_show()
}

fn confirm_update_during_training(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    app.dialog()
        .message(
            "Training is starting or still running. Updating now stops the \
             run and loses progress since the last checkpoint.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Training in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Update anyway".to_string(),
            "Keep training".to_string(),
        ))
        .blocking_show()
}

fn confirm_update_during_downloads(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    app.dialog()
        .message(
            "Downloads are still running. Updating now stops the backend and \
             cancels the downloads in progress.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Downloads in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Update anyway".to_string(),
            "Keep downloading".to_string(),
        ))
        .blocking_show()
}

/// renderer-owned downloads, shell updates and unsaved transcripts must also protect native quit.
#[derive(Default)]
pub struct RendererActivity {
    pub downloads: bool,
    pub shell_update: bool,
    pub unsaved_transcript: bool,
}

pub type RendererActivityState = std::sync::Arc<std::sync::Mutex<RendererActivity>>;

fn new_renderer_activity_state() -> RendererActivityState {
    std::sync::Arc::new(std::sync::Mutex::new(RendererActivity::default()))
}

fn apply_renderer_activity(state: &RendererActivityState, kind: &str, active: bool) {
    if let Ok(mut activity) = state.lock() {
        match kind {
            "downloads" => activity.downloads = active,
            "shell_update" => activity.shell_update = active,
            "unsaved_transcript" => activity.unsaved_transcript = active,
            // An unknown kind is a renderer/Rust mismatch, never a reason to flip a flag.
            _ => {}
        }
    }
}

#[tauri::command]
fn set_renderer_activity(state: tauri::State<'_, RendererActivityState>, kind: &str, active: bool) {
    apply_renderer_activity(state.inner(), kind, active);
}

fn current_renderer_activity(app: &tauri::AppHandle) -> RendererActivity {
    let Some(state) = app.try_state::<RendererActivityState>() else {
        return RendererActivity::default();
    };
    state
        .lock()
        .map(|activity| RendererActivity {
            downloads: activity.downloads,
            shell_update: activity.shell_update,
            unsaved_transcript: activity.unsaved_transcript,
        })
        .unwrap_or_default()
}

fn confirm_quit_with_unsaved_transcript(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    if !current_renderer_activity(app).unsaved_transcript {
        return true;
    }
    app.dialog()
        .message("A transcript could not be saved. Download a copy before quitting to keep it.")
        .kind(MessageDialogKind::Warning)
        .title("Unsaved transcript")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep open".to_string(),
        ))
        .blocking_show()
}

fn confirm_quit_during_shell_update(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    if !current_renderer_activity(app).shell_update {
        return true;
    }
    app.dialog()
        .message(
            "The app update is still installing. Quitting now interrupts the \
             installer part-way and can leave the app half-updated.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Update in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep updating".to_string(),
        ))
        .blocking_show()
}

fn confirm_quit_during_downloads(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    if !current_renderer_activity(app).downloads {
        return true;
    }
    app.dialog()
        .message(
            "Downloads are still running. Quitting now stops the backend and \
             cancels the downloads in progress.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Downloads in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep downloading".to_string(),
        ))
        .blocking_show()
}

/// Cleanup SIGTERMs the installer, leaving a venv that cannot start. Never called from
/// RunEvent::Exit, which must not block on a dialog.
fn confirm_quit_during_install(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    if !install_is_active(app) {
        return true;
    }
    app.dialog()
        .message(
            "Unsloth is still installing. Quitting now stops it part-way and \
             leaves the installation incomplete, so it will need to be repaired before \
             it can start.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Installation in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep installing".to_string(),
        ))
        .blocking_show()
}

/// A killed update leaves the venv unusable until repaired.
fn confirm_quit_during_update(app: &tauri::AppHandle) -> bool {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

    let Some(update_state) = app.try_state::<update::UpdateState>() else {
        return true;
    };
    if !update::is_update_running(&update_state) {
        return true;
    }
    app.dialog()
        .message(
            "Unsloth is still updating. Quitting now stops it part-way and \
             leaves the installation incomplete, so it will need to be repaired before \
             it can start.",
        )
        .kind(MessageDialogKind::Warning)
        .title("Update in progress")
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Quit anyway".to_string(),
            "Keep updating".to_string(),
        ))
        .blocking_show()
}

/// Let a later exit run cleanup again after a cancelled or failed installer spent the guard.
fn reset_termination_cleanup() {
    match TERMINATION_CLEANUP.lock() {
        Ok(mut done) => *done = false,
        Err(poisoned) => *poisoned.into_inner() = false,
    }
}

/// AppKit termination must decide synchronously: terminate now or NSTerminateLater.
#[cfg(target_os = "macos")]
fn quit_requires_confirmation(app: &tauri::AppHandle) -> bool {
    let update_active = app
        .try_state::<update::UpdateState>()
        .is_some_and(|state| update::is_update_running(&state));
    let renderer = current_renderer_activity(app);
    install_is_active(app)
        || update_active
        || renderer.shell_update
        || renderer.unsaved_transcript
        || training_is_active(app)
        || renderer.downloads
}

fn stop_speech_on_main_page_load(
    webview: &tauri::Webview,
    payload: &tauri::webview::PageLoadPayload<'_>,
) {
    #[cfg(target_os = "linux")]
    if webview.label() == "main"
        && matches!(payload.event(), tauri::webview::PageLoadEvent::Started)
    {
        if let Some(playback) = webview.try_state::<Mutex<linux_speech::Playback>>() {
            linux_speech::stop_active(&playback);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (webview, payload);
}

fn cleanup_child_processes(app: &tauri::AppHandle) {
    // Resettable, not `Once`. The flag is set after the body, so a panicking cleanup poisons the
    // lock and the next caller retries instead of exiting with an unreaped backend.
    let mut done = match TERMINATION_CLEANUP.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            warn!("Previous termination cleanup panicked, retrying it");
            poisoned.into_inner()
        }
    };
    if *done {
        return;
    }
    #[cfg(target_os = "linux")]
    if let Some(playback) = app.try_state::<Mutex<linux_speech::Playback>>() {
        linux_speech::stop_before_exit(&playback);
    }
    {
        let diagnostics_state = app
            .try_state::<diagnostics::DiagnosticsState>()
            .map(|state| state.inner().clone());
        if let Some(install_state) = app.try_state::<install::InstallState>() {
            if let Some(diagnostics) = diagnostics_state.as_ref() {
                install::record_install_intentional_stop(&install_state, diagnostics);
            }
            let _ = install::stop_install(&install_state);
        }
        if let Some(update_state) = app.try_state::<update::UpdateState>() {
            if let Some(diagnostics) = diagnostics_state.as_ref() {
                update::record_update_intentional_stop(&update_state, diagnostics);
            }
            let _ = update::stop_update(&update_state);
        }
        if let Some(backend_state) = app.try_state::<process::BackendState>() {
            let shutdown = app
                .try_state::<process::ShutdownFlag>()
                .expect("ShutdownFlag must be managed");
            let _ = process::stop_backend(&backend_state, &shutdown, diagnostics_state.as_ref());
        }
    }
    *done = true;
}

/// The backend is its own process-group leader and Tauri installs no signal handler, so reap it
/// here. Windows uses the kill-on-close job in `windows_job`.
#[cfg(unix)]
fn setup_unix_termination_signals(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGQUIT, SIGTERM};
    use signal_hook::iterator::Signals;

    let mut signals = Signals::new([SIGHUP, SIGINT, SIGQUIT, SIGTERM])?;
    let app_handle = app.handle().clone();
    std::thread::Builder::new()
        .name("desktop-termination-signal".to_string())
        .spawn(move || {
            // Exit regardless of cleanup success, or SIGTERM leaves the app running and the backend
            // orphaned.
            let cleanup_and_exit = |app: &tauri::AppHandle, exit_code: i32| {
                // No visibility read: it waits on the UI thread, and a hung UI must not block the reap.
                if let Some(window) = app.get_window("main") {
                    let _ = window.hide();
                }
                let cleanup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    cleanup_child_processes(app)
                }));
                if cleanup.is_err() {
                    warn!("Termination cleanup panicked, exiting anyway");
                }
                app.exit(exit_code);
            };

            for signal in signals.forever() {
                let name = signal_hook::low_level::signal_name(signal).unwrap_or("unknown signal");
                let exit_code = 128 + signal;
                match native_termination(&UNIX_NATIVE_TERMINATION_SEEN, &UNIX_TERMINATION_REQUESTED)
                {
                    NativeTermination::ForceExit => {
                        // A repeat signal means stop waiting: exit straight away.
                        warn!("Received {name} ({signal}) while cleaning up, exiting immediately");
                        // SAFETY: this is an explicit forced exit. libc exit handlers may wait on
                        // GTK/driver locks held by the cleanup we are being asked to abandon.
                        unsafe { libc::_exit(exit_code) };
                    }
                    NativeTermination::JoinCleanup => {
                        info!("Received {name} ({signal}) during the supervisor's shutdown");
                        continue;
                    }
                    NativeTermination::StartCleanup => {}
                }
                info!("Received Unix termination signal {name} ({signal})");

                // Clean up on another thread so this one can still observe a repeat signal.
                let cleanup_handle = app_handle.clone();
                let cleanup = std::thread::Builder::new()
                    .name("desktop-termination-cleanup".to_string())
                    .spawn(move || cleanup_and_exit(&cleanup_handle, exit_code));
                if let Err(error) = cleanup {
                    warn!("Could not spawn termination cleanup thread: {error}");
                    cleanup_and_exit(&app_handle, exit_code);
                }
            }
        })?;
    Ok(())
}

fn show_main_window(app: &tauri::AppHandle) {
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    // Not get_webview_window: that is None while browser views are children of the window.
    if let Some(window) = app.get_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
        #[cfg(target_os = "linux")]
        linux_gpu_supervisor::note_window_shown();
    }
    browser_webview::window_changed(app, None);
}

/// The frontend calls this once the main window is on screen. Under the GPU supervisor it is
/// the point after which a crash is no longer a launch failure.
#[tauri::command]
fn renderer_ready(app: tauri::AppHandle) {
    // Frontend shows the window itself, bypassing show_main_window; a prior close set the policy.
    #[cfg(target_os = "macos")]
    if app
        .get_window("main")
        .is_some_and(|window| window.is_visible().unwrap_or(false))
    {
        let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = app;
    #[cfg(target_os = "linux")]
    linux_gpu_supervisor::note_window_shown();
}

/// Restart to apply a new GPU rendering setting, through the same confirmations as Quit.
/// False when a quit is already waiting for an answer.
#[tauri::command]
fn relaunch_to_apply_gpu_rendering(app: tauri::AppHandle) -> bool {
    spawn_quit_confirmation(&app, None, |app, proceed| {
        if !proceed {
            info!("GPU rendering relaunch cancelled");
            return;
        }
        if let Err(error) = mark_in_app_relaunch(app.clone()) {
            warn!("Could not mark the GPU rendering relaunch: {error}");
        }
        info!("Relaunching to apply the GPU rendering setting");
        app.request_restart();
    })
}

struct QuitConfirmationState {
    in_progress: bool,
    #[cfg(target_os = "macos")]
    termination_reply_pending: bool,
}

static QUIT_CONFIRMATION_STATE: Mutex<QuitConfirmationState> = Mutex::new(QuitConfirmationState {
    in_progress: false,
    #[cfg(target_os = "macos")]
    termination_reply_pending: false,
});

fn lock_quit_confirmation_state() -> MutexGuard<'static, QuitConfirmationState> {
    QUIT_CONFIRMATION_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Clears the flag on cancel, spawn failure, or panic, so a quit cannot leave the app inert.
struct QuitGuard {
    active: bool,
}

impl QuitGuard {
    fn new() -> Self {
        Self { active: true }
    }

    /// Atomically close this confirmation to new attachments and take the AppKit reply, if any.
    fn finish(mut self) -> bool {
        let mut state = lock_quit_confirmation_state();
        state.in_progress = false;
        #[cfg(target_os = "macos")]
        let reply_pending = std::mem::take(&mut state.termination_reply_pending);
        #[cfg(not(target_os = "macos"))]
        let reply_pending = false;
        self.active = false;
        reply_pending
    }
}

impl Drop for QuitGuard {
    fn drop(&mut self) {
        if self.active {
            let mut state = lock_quit_confirmation_state();
            state.in_progress = false;
            #[cfg(target_os = "macos")]
            {
                state.termination_reply_pending = false;
            }
        }
    }
}

fn begin_quit() -> Option<QuitGuard> {
    let mut state = lock_quit_confirmation_state();
    if state.in_progress {
        return None;
    }
    state.in_progress = true;
    Some(QuitGuard::new())
}

#[cfg(target_os = "macos")]
enum TerminationConfirmation {
    Now,
    Start(QuitGuard),
    Attached,
    Duplicate,
}

/// Atomically attach AppKit to a visible confirmation or reserve the guard for a new one.
#[cfg(target_os = "macos")]
fn begin_or_attach_termination(needs_quit_thread: bool) -> TerminationConfirmation {
    let mut state = lock_quit_confirmation_state();
    if state.termination_reply_pending {
        return TerminationConfirmation::Duplicate;
    }
    if state.in_progress {
        state.termination_reply_pending = true;
        return TerminationConfirmation::Attached;
    }
    if !needs_quit_thread {
        return TerminationConfirmation::Now;
    }
    state.in_progress = true;
    state.termination_reply_pending = true;
    TerminationConfirmation::Start(QuitGuard::new())
}

#[cfg(target_os = "macos")]
fn take_pending_termination_reply() -> bool {
    let mut state = lock_quit_confirmation_state();
    std::mem::take(&mut state.termination_reply_pending)
}

/// A guard so an unwinding reap, which leaves the app up, brings back the window it hid.
struct HiddenForQuit<S: FnOnce()> {
    show: Option<S>,
}

impl<S: FnOnce()> HiddenForQuit<S> {
    fn keep(mut self) {
        self.show = None;
    }
}

impl<S: FnOnce()> Drop for HiddenForQuit<S> {
    fn drop(&mut self) {
        if let Some(show) = self.show.take() {
            show();
        }
    }
}

/// Minimized counts as visible; an unreadable visibility hides. Hidden (tray, `--hidden`) is left alone.
fn main_window_needs_hiding(
    main_window_visible: impl FnOnce() -> Option<Result<bool, String>>,
) -> bool {
    match main_window_visible() {
        None => false,
        Some(Ok(visible)) => visible,
        Some(Err(error)) => {
            warn!("Could not read the main window visibility ({error}); hiding it anyway");
            true
        }
    }
}

/// The hide only lands once the event loop runs again: never call this on the main thread before blocking it.
fn hide_main_window_for_quit(app: &tauri::AppHandle) -> bool {
    let hide = main_window_on_screen(app);
    // Not get_webview_window: that is None while browser views are children of the window.
    if let Some(window) = app.get_window("main").filter(|_| hide) {
        let _ = window.hide();
        browser_webview::window_changed(app, None);
    }
    hide
}

fn main_window_on_screen(app: &tauri::AppHandle) -> bool {
    main_window_needs_hiding(|| {
        app.get_window("main")
            .map(|window| window.is_visible().map_err(|e| e.to_string()))
    })
}

/// Confirm, hide, reap, in that order; returns whether to exit.
fn quit_sequence(
    confirm: impl Fn() -> bool,
    hide: impl FnOnce() -> bool,
    reap: impl FnOnce(),
    show: impl FnOnce(),
) -> bool {
    if !confirm() {
        return false;
    }
    // Asked after the confirmations, so a declined quit never does the blocking visibility read.
    let hidden = hide().then(|| HiddenForQuit { show: Some(show) });
    reap();
    if let Some(hidden) = hidden {
        hidden.keep();
    }
    true
}

/// `reserved_guard` lets AppKit atomically attach-or-reserve before spawning.
fn spawn_quit_confirmation<F>(
    app: &tauri::AppHandle,
    reserved_guard: Option<QuitGuard>,
    done: F,
) -> bool
where
    F: FnOnce(&tauri::AppHandle, bool) + Send + 'static,
{
    let guard = match reserved_guard {
        Some(guard) => guard,
        None => {
            let Some(guard) = begin_quit() else {
                info!("Quit already awaiting confirmation, ignoring the repeat request");
                return false;
            };
            guard
        }
    };
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("request-quit".to_string())
        .spawn(move || {
            // Driven from here so the tray Quit is covered on the same terms as the close button.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                quit_sequence(
                    || {
                        confirm_quit_during_install(&app)
                            && confirm_quit_during_update(&app)
                            && confirm_quit_during_shell_update(&app)
                            && confirm_quit_during_training(&app)
                            && confirm_quit_with_unsaved_transcript(&app)
                            && confirm_quit_during_downloads(&app)
                    },
                    || hide_main_window_for_quit(&app),
                    || cleanup_child_processes(&app),
                    || show_main_window(&app),
                )
            }));
            let proceed = result.as_ref().copied().unwrap_or(false);
            let reply_pending = guard.finish();
            #[cfg(target_os = "macos")]
            if reply_pending {
                reply_to_termination_request(&app, proceed);
            }
            if let Err(payload) = result {
                std::panic::resume_unwind(payload);
            }
            done(&app, proceed);
        });
    if let Err(error) = spawned {
        warn!("Could not spawn the quit thread: {error}");
        return false;
    }
    true
}

/// Never exit first: that would orphan the backend tree. Exit's cleanup is an idempotent safety net.
fn request_quit(app: &tauri::AppHandle) {
    spawn_quit_confirmation(app, None, |app, proceed| {
        if proceed {
            app.exit(0);
        }
    });
}

#[cfg(target_os = "macos")]
const APP_QUIT_MENU_ID: &str = "app-quit";

/// Replace the native Quit role so Cmd+Q enters the same guarded confirmation path as the tray.
#[cfg(target_os = "macos")]
fn setup_quit_menu(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let handle = app.handle();
    let menu = tauri::menu::Menu::default(handle)?;
    let Some(app_menu) = menu
        .items()?
        .first()
        .and_then(|item| item.as_submenu().cloned())
    else {
        return Ok(());
    };
    if let Some(quit) = app_menu.items()?.last() {
        app_menu.remove(quit)?;
    }
    let quit = MenuItemBuilder::with_id(APP_QUIT_MENU_ID, "Quit Unsloth")
        .accelerator("CmdOrCtrl+Q")
        .build(app)?;
    app_menu.append(&quit)?;
    app_menu::setup_app_menus(app, &menu)?;
    app.set_menu(menu)?;
    app.on_menu_event(|app, event| {
        if event.id() == APP_QUIT_MENU_ID {
            request_quit(app);
        } else if event.id() == app_menu::RELOAD_WINDOW_MENU_ID {
            renderer_recovery::reload_requested(app);
        } else {
            app_menu::handle_menu_event(app, event.id().as_ref());
        }
    });
    Ok(())
}

#[cfg(target_os = "macos")]
static TERMINATE_APP_HANDLE: std::sync::OnceLock<tauri::AppHandle> = std::sync::OnceLock::new();

#[cfg(target_os = "macos")]
extern "C-unwind" fn application_should_terminate(
    _this: *mut objc2::runtime::AnyObject,
    _cmd: objc2::runtime::Sel,
    _sender: *mut objc2::runtime::AnyObject,
) -> usize {
    const NS_TERMINATE_CANCEL: usize = 0;
    const NS_TERMINATE_NOW: usize = 1;
    const NS_TERMINATE_LATER: usize = 2;

    let Some(app) = TERMINATE_APP_HANDLE.get() else {
        return NS_TERMINATE_NOW;
    };
    // NSTerminateNow reaps in RunEvent::Exit, which blocks the main thread with the window still up.
    match begin_or_attach_termination(quit_requires_confirmation(app) || main_window_on_screen(app)) {
        TerminationConfirmation::Now => NS_TERMINATE_NOW,
        TerminationConfirmation::Attached => NS_TERMINATE_LATER,
        TerminationConfirmation::Duplicate => NS_TERMINATE_CANCEL,
        TerminationConfirmation::Start(guard) => {
            if spawn_quit_confirmation(app, Some(guard), |_, _| {}) {
                NS_TERMINATE_LATER
            } else {
                // The worker never started, so no caller can deliver the promised reply.
                take_pending_termination_reply();
                NS_TERMINATE_CANCEL
            }
        }
    }
}

/// AppKit expects it on the main thread; if that loop is gone, so is the request.
#[cfg(target_os = "macos")]
fn reply_to_termination_request(app: &tauri::AppHandle, proceed: bool) {
    use objc2::runtime::{AnyObject, Bool};

    let result = app.run_on_main_thread(move || unsafe {
        let nsapp: *mut AnyObject =
            objc2::msg_send![objc2::class!(NSApplication), sharedApplication];
        let () = objc2::msg_send![nsapp, replyToApplicationShouldTerminate: Bool::new(proceed)];
    });
    if let Err(error) = result {
        warn!("Could not reply to the pending termination request: {error}");
    }
}

/// tao leaves `applicationShouldTerminate:` unimplemented, so Dock/logout/AppleScript quits skip
/// the menu handler. Add it: defer with NSTerminateLater while a run is active.
#[cfg(target_os = "macos")]
fn setup_terminate_interception(app: &tauri::App) {
    use objc2::ffi::{class_addMethod, object_getClass};
    use objc2::runtime::{AnyObject, Imp, Sel};

    let _ = TERMINATE_APP_HANDLE.set(app.handle().clone());
    unsafe {
        let nsapp: *mut AnyObject =
            objc2::msg_send![objc2::class!(NSApplication), sharedApplication];
        let delegate: *mut AnyObject = objc2::msg_send![nsapp, delegate];
        if delegate.is_null() {
            warn!("No NSApplication delegate; external quits will not be confirmed");
            return;
        }
        let imp: Imp = std::mem::transmute(
            application_should_terminate
                as extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject) -> usize,
        );
        let added = class_addMethod(
            object_getClass(delegate).cast_mut(),
            objc2::sel!(applicationShouldTerminate:),
            imp,
            c"Q@:@".as_ptr(),
        );
        if !added.as_bool() {
            warn!(
                "Could not hook applicationShouldTerminate; external quits will not be confirmed"
            );
        }
    }
}

struct TrayServerToggle(MenuItem<tauri::Wry>);

fn tray_toggle_label(status: &str) -> (&'static str, bool) {
    match status {
        "running" => ("Stop Server", true),
        "stopped" | "error" => ("Start Server", true),
        "starting" => ("Starting\u{2026}", false),
        _ => ("Start Server", false),
    }
}

#[tauri::command]
fn set_tray_server_status(app: tauri::AppHandle, status: String) {
    if let Some(toggle) = app.try_state::<TrayServerToggle>() {
        let (text, enabled) = tray_toggle_label(&status);
        let _ = toggle.0.set_text(text);
        let _ = toggle.0.set_enabled(enabled);
    }
}

fn setup_tray(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let open = MenuItemBuilder::with_id("open", "Open Unsloth").build(app)?;
    let toggle = MenuItemBuilder::with_id("toggle", "Start/Stop Server").build(app)?;
    let quit = MenuItemBuilder::with_id("quit", "Quit").build(app)?;
    let menu = MenuBuilder::new(app)
        .items(&[&open, &toggle, &quit])
        .build()?;
    app.manage(TrayServerToggle(toggle));

    // macOS renders tray images at 18 points: embed the 36 px scale; template mode adapts the color.
    #[cfg(target_os = "macos")]
    let tray_icon = tauri::include_image!("./icons/tray-icon@2x.png");
    #[cfg(not(target_os = "macos"))]
    let tray_icon = tauri::include_image!("./icons/tray-icon-color.png");

    let tray = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .tooltip("Unsloth")
        .icon(tray_icon)
        .icon_as_template(cfg!(target_os = "macos"))
        .on_menu_event(move |app, event| match event.id().as_ref() {
            "open" => show_main_window(app),
            "toggle" => {
                let _ = app.emit("tray-toggle-server", ());
            }
            "quit" => request_quit(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        })
        .build(app)?;

    #[cfg(target_os = "macos")]
    {
        let visible = stored_tray_icon_visible_preference(app.handle());
        if let Err(error) = apply_tray_icon_visible(&tray, visible) {
            warn!("Could not apply the stored tray icon visibility: {error}");
        }
    }
    #[cfg(not(target_os = "macos"))]
    drop(tray);

    Ok(())
}

// Same call Tauri's PathResolver uses for LocalData/<bid>, with passwd/known-folder fallbacks.
fn webview_profile_root(bundle_id: &str) -> Option<std::path::PathBuf> {
    dirs::data_local_dir().map(|d| d.join(bundle_id))
}

// Clear WebView caches after an update, which ran setup while the old WebView held them.
// Version-stamped, cache-only, mirroring setup.sh _clear_webview_caches / setup.ps1.
#[must_use]
fn clear_webview_caches(bundle_id: &str, version: &str) -> Option<fs::File> {
    let root = webview_profile_root(bundle_id)?;
    // Claim the profile lock BEFORE reading the stamp and keep it, so a newer executable started
    // alongside cannot delete this instance's live profile.
    let _ = fs::create_dir_all(&root);
    let lock = fs::File::create(root.join(".webview-cache-lock")).ok()?;
    lock.try_lock().ok()?;
    let stamp = root.join(".webview-cache-cleared");
    if fs::read_to_string(&stamp).is_ok_and(|v| v.trim() == version) {
        return Some(lock);
    }

    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        let profile = root.join("EBWebView").join("Default");
        for sub in ["Cache", "Code Cache", "GPUCache", "Service Worker"] {
            paths.push(profile.join(sub));
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(caches) = dirs::cache_dir() {
        // Library/WebKit/<bid> is user storage and is left alone.
        paths.push(caches.join(bundle_id));
    }
    #[cfg(target_os = "linux")]
    for sub in ["WebKitCache", "CacheStorage", "serviceworkers"] {
        paths.push(root.join(sub));
    }

    let mut cleared = true;
    for p in &paths {
        // Absent is normal; anything else shows up as a stale frontend, so log it.
        if let Err(e) = fs::remove_dir_all(p) {
            if e.kind() != std::io::ErrorKind::NotFound {
                warn!("could not clear WebView cache {}: {e}", p.display());
                cleared = false;
            }
        }
    }
    // Do not stamp a partial clear, or later launches skip the retry.
    if cleared {
        let _ = fs::write(&stamp, version);
    }
    Some(lock)
}

// Never dropped: the lock has to outlive the clear (see the function).
static WEBVIEW_PROFILE_LOCK: std::sync::OnceLock<Option<fs::File>> = std::sync::OnceLock::new();

// Register directly after tauri_plugin_single_instance: setup hooks run in registration order
// inside Builder::build(), before the window's WebView locks these files.
fn webview_cache_plugin<R: tauri::Runtime>() -> tauri::plugin::TauriPlugin<R> {
    tauri::plugin::Builder::new("unsloth-webview-cache")
        .setup(|app, _api| {
            let version = app.package_info().version.to_string();
            let _ =
                WEBVIEW_PROFILE_LOCK.set(clear_webview_caches(&app.config().identifier, &version));
            Ok(())
        })
        .build()
}

/// Mirror endpoints for the webview CSP: this process, plus any backend it adopts.
fn configured_hf_endpoints() -> Vec<String> {
    let mut raw: Vec<String> = ["HF_ENDPOINT", "HF_DATASETS_SERVER"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok())
        .collect();
    // An adopted backend may have been started with an HF_ENDPOINT this process lacks.
    raw.extend(desktop_backend_owner::recorded_hf_endpoints());
    csp_sources_from(raw)
}

fn csp_sources_from(raw: Vec<String>) -> Vec<String> {
    let mut sources: Vec<String> = Vec::new();
    for value in raw {
        let value = value.trim().to_string();
        if value.is_empty() {
            continue;
        }
        let with_scheme =
            if value.contains("://") { value } else { format!("https://{value}") };
        let trimmed = with_scheme.trim_end_matches('/');
        let normalised = match split_scheme(trimmed) {
            Some((scheme, rest)) => format!("{scheme}://{rest}"),
            None => trimmed.to_string(),
        };
        if !is_usable_csp_source(&normalised) {
            continue;
        }
        let source = csp_origin_of(&normalised);
        if !sources.contains(&source) {
            sources.push(source);
        }
    }
    sources
}

/// Split "scheme://rest", scheme lowercased (RFC 3986 3.1).
fn split_scheme(endpoint: &str) -> Option<(String, &str)> {
    endpoint
        .split_once("://")
        .map(|(scheme, rest)| (scheme.to_ascii_lowercase(), rest))
}

/// Mirrors `utils/hf_endpoint.py::is_loopback_host`.
fn is_loopback_host(authority: &str) -> bool {
    let host = match authority.rsplit_once(':') {
        Some((h, port)) if !authority.ends_with(']') && port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => authority,
    };
    let host = host.trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    // Parsed, not string-matched: 0:0:0:0:0:0:0:1 is ::1, and 127.x.y.z all count.
    matches!(host.parse::<std::net::IpAddr>(), Ok(ip) if ip.is_loopback())
}

/// A host-source is matched as a string (CSP3 6.7.2.5) and the browser sends the compressed form.
fn canonical_authority(authority: &str) -> String {
    let (host, port) = match authority.strip_prefix('[') {
        Some(rest) => match rest.split_once(']') {
            Some((host, tail)) => (host, tail),
            None => return authority.to_string(),
        },
        None => return authority.to_string(),
    };
    match host.parse::<std::net::Ipv6Addr>() {
        Ok(ip) => format!("[{ip}]{port}"),
        Err(_) => authority.to_string(),
    }
}

/// A host-source with a path is matched EXACTLY unless it ends in a slash (CSP3 6.7.2.7).
fn csp_origin_of(endpoint: &str) -> String {
    match split_scheme(endpoint) {
        Some((scheme, rest)) => {
            let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
            format!("{scheme}://{}", canonical_authority(authority))
        }
        None => endpoint.to_string(),
    }
}

/// Mirrors `utils/hf_endpoint.py::_sanitize`, so the CSP and /api/health agree.
fn is_usable_csp_source(endpoint: &str) -> bool {
    let (scheme, authority) = match split_scheme(endpoint) {
        Some((scheme, rest)) if scheme == "http" || scheme == "https" => (scheme, rest),
        _ => return false,
    };
    if endpoint
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, ';' | ',' | '\'' | '"' | '\\'))
    {
        return false;
    }
    // No IDNA encoder here, and latin-1 CSP headers on the backend.
    if !endpoint.is_ascii() {
        return false;
    }
    let host = authority
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if host.is_empty() || host.contains('@') || authority.contains('?') || authority.contains('#') {
        return false;
    }
    if host.contains('*') {
        return false;
    }
    // Hub calls carry the user's token: http off-box puts it on the wire.
    if scheme == "http" && !is_loopback_host(host) {
        return false;
    }
    // "javascript:alert(1)" arrives as "https://javascript:alert(1)".
    match host.rsplit_once(':') {
        Some((_, port)) if !host.ends_with(']') => {
            !port.is_empty() && port.chars().all(|c| c.is_ascii_digit())
        }
        _ => true,
    }
}

/// Matched on the directive's first token, so a hostname containing it cannot match.
fn append_connect_sources(policy: &mut String, sources: &[String]) -> bool {
    append_sources_to(policy, "connect-src", sources)
}

/// img-src and media-src carry a bare `https:`, which does not cover a plain-HTTP loopback mirror.
fn append_sources_to(policy: &mut String, directive_name: &str, sources: &[String]) -> bool {
    let mut appended = false;
    let rebuilt: Vec<String> = policy
        .split(';')
        .map(|directive| directive.trim())
        .filter(|directive| !directive.is_empty())
        .map(|directive| {
            let is_target = directive
                .split_whitespace()
                .next()
                .is_some_and(|name| name.eq_ignore_ascii_case(directive_name));
            if !is_target || appended {
                return directive.to_string();
            }
            let existing: Vec<&str> = directive.split_whitespace().collect();
            let mut tokens = existing.clone();
            for source in sources {
                if !existing.iter().any(|token| *token == source.as_str()) {
                    tokens.push(source);
                }
            }
            appended = true;
            tokens.join(" ")
        })
        .collect();
    if appended {
        *policy = rebuilt.join("; ");
    }
    appended
}

/// Tauri builds the CSP header from the Context config per request, so this covers the static window.
fn extend_csp_with_hf_endpoints<R: tauri::Runtime>(context: &mut tauri::Context<R>) {
    let endpoints = configured_hf_endpoints();
    if endpoints.is_empty() {
        return;
    }
    if let Some(tauri::utils::config::Csp::Policy(policy)) =
        context.config_mut().app.security.csp.as_mut()
    {
        append_connect_sources(policy, &endpoints);
        let assets: Vec<String> = endpoints
            .iter()
            .filter(|e| e.starts_with("http://"))
            .cloned()
            .collect();
        if !assets.is_empty() {
            append_sources_to(policy, "img-src", &assets);
            append_sources_to(policy, "media-src", &assets);
        }
    }
}

fn main() {
    // AppRun's host-stack probe: answer and exit before anything else loads or logs.
    #[cfg(target_os = "linux")]
    if let Some(code) = appimage_webkit::run_probe() {
        std::process::exit(code);
    }
    #[cfg(target_os = "linux")]
    if let Some(result) = debian_update::run_installer() {
        match result {
            Ok(()) => std::process::exit(0),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
    }

    // Must precede any Xlib call; see x11_threads.
    x11_threads::init_x11_threads();

    // Before the first child process: every child inherits it.
    #[cfg(windows)]
    windows_error_boxes::turn_off();

    let mut context = tauri::generate_context!();
    let config_dir = dirs::config_dir().map(|dir| dir.join(&context.config().identifier));
    // Read before the webview starts: a changed setting applies on the next launch.
    let gpu_setting = gpu_rendering::launch_setting(config_dir.as_deref());
    let spellcheck_language = spellcheck_language::launch_setting(config_dir.as_deref());
    desktop_port::init_launch_saved_port(config_dir.as_deref());

    // A supervised GPU launch (see linux_gpu_supervisor) learns that from inherited state.
    #[cfg(target_os = "linux")]
    let gpu_child = linux_gpu_supervisor::take_child_channel();
    #[cfg(target_os = "linux")]
    linux_gpu_supervisor::install_gdk_hook();

    // Pick a WebKitGTK rendering fallback before any GTK/WebKit object is initialized.
    #[cfg(target_os = "linux")]
    let mut gpu_notes: Vec<String> = Vec::new();
    #[cfg(target_os = "linux")]
    let mut gpu_fallback_active = gpu_child.fallback.is_some();
    #[cfg(target_os = "linux")]
    let webkit_rendering =
        linux_webkit::configure_renderer(gpu_setting, |webkit_version, wayland_session| {
            let key = gpu_rendering::HostKey {
                webkit_version,
                nvidia_driver: linux_webkit::nvidia_driver_version_line(),
                wayland_session,
            };
            if let Some(dir) = config_dir.as_deref() {
                match gpu_rendering::check_unsafe_flag(dir, &key) {
                    gpu_rendering::FlagState::Honoured => gpu_fallback_active = true,
                    gpu_rendering::FlagState::Cleared(line) => gpu_notes.push(line),
                    gpu_rendering::FlagState::Absent => {}
                }
            }
            gpu_fallback_active
        });
    #[cfg(target_os = "linux")]
    let memory_pressure_monitor = linux_webkit::configure_memory_pressure_monitor();

    // Error 71 kills a GPU launch before anything can catch it in-process, so a parent watches
    // and relaunches on the CPU path. It never starts GTK, Tauri or the single-instance lock.
    #[cfg(target_os = "linux")]
    if !gpu_child.supervised
        && (webkit_rendering.wants_supervision() || linux_gpu_supervisor::test_hook_requested())
    {
        if let Some(dir) = config_dir.clone() {
            let key = gpu_rendering::HostKey {
                webkit_version: webkit_rendering.webkit_version,
                nvidia_driver: linux_webkit::nvidia_driver_version_line(),
                wayland_session: webkit_rendering.wayland_session,
            };
            let log_path = tauri_log_path();
            let log = |line: &str| append_supervisor_log(log_path.as_deref(), line);
            // The child re-plans and sees no flag, so a flag this parent dropped is logged here.
            for note in &gpu_notes {
                log(note);
            }
            let started = linux_gpu_supervisor::run_parent(
                || {
                    if let Err(error) = gpu_rendering::write_unsafe_flag(&dir, &key) {
                        log(&format!("Could not save the GPU rendering fallback flag: {error}"));
                    }
                },
                log,
            );
            // run_parent only returns when it could not start the app.
            let Err(error) = started;
            append_supervisor_log(
                tauri_log_path().as_deref(),
                &format!("GPU rendering supervisor could not start the app ({error}); running unsupervised"),
            );
        }
    }

    #[cfg(windows)]
    {
        let gpu_args = gpu_rendering::windows_main_browser_args(gpu_setting);
        if gpu_setting == gpu_rendering::GpuRendering::Off {
            gpu_rendering::set_pages_disable_gpu(true);
        }
        // Main window only: browser-panel pages have their own profile and keep the system language.
        let args = spellcheck_language::with_windows_lang(gpu_args, spellcheck_language.as_deref());
        if let Some(window) = context.config_mut().app.windows.get_mut(0) {
            window.additional_browser_args = Some(args);
        }
    }
    let spellcheck_launch = spellcheck_language::LaunchState {
        language: spellcheck_language.clone(),
        configurable: spellcheck_language::PLATFORM_CONFIGURABLE
            && !(cfg!(target_os = "linux")
                && appimage_webkit::bundled_runtime(|name| std::env::var_os(name))),
    };

    #[cfg(target_os = "linux")]
    let gpu_launch = gpu_rendering::LaunchState::new(
        gpu_setting,
        gpu_fallback_active,
        webkit_rendering.env_override,
        gpu_rendering::old_webkit_warning(
            webkit_rendering.webkit_version,
            webkit_rendering.wayland_session,
        ),
        linux_webkit::old_nvidia_driver_warning(
            webkit_rendering.nvidia_driver_branch,
            webkit_rendering.wayland_session,
        ),
        webkit_rendering.cpu_painting,
        linux_webkit::legacy_compositor(webkit_rendering.webkit_version),
    );
    #[cfg(not(target_os = "linux"))]
    let gpu_launch =
        gpu_rendering::LaunchState::new(gpu_setting, false, None, None, None, false, false);
    // Fix PATH for GUI apps (macOS .app bundles, Linux AppImage, Windows)
    // GUI apps don't inherit shell dotfile PATH — this spawns the user's
    // login shell to source .zshrc/.bashrc/.profile and sets PATH properly.
    shell_path::fix_path();

    setup_logging();
    log_panics();
    info!("Unsloth desktop app starting");
    #[cfg(target_os = "linux")]
    if std::env::var_os("APPIMAGE").is_some() {
        let (major, minor, micro) = appimage_webkit::linked_webkit_version();
        info!(
            "AppImage WebKitGTK runtime: {}; WebKitGTK {major}.{minor}.{micro}",
            appimage_webkit::mode_label(|name| std::env::var_os(name))
        );
        if let Some((reason, actionable)) =
            appimage_webkit::bundled_reason(|name| std::env::var_os(name))
        {
            let line = format!(
                "AppImage runs on its bundled Ubuntu 22.04 WebKitGTK and libsoup, not the host's: \
                 {reason}"
            );
            if actionable {
                warn!("{line}");
            } else {
                info!("{line}");
            }
        }
    }
    #[cfg(target_os = "linux")]
    if appimage_webkit::host_lacks_audio_sink() {
        warn!(
            "GStreamer has no autoaudiosink plugin: WebKitGTK aborts a page on its first audio or \
             video. Install GStreamer's good plugins (gst-plugins-good, gstreamer1.0-plugins-good)."
        );
    }
    #[cfg(target_os = "macos")]
    macos_event_guard::install();

    #[cfg(target_os = "linux")]
    if let Some((variables, reason)) = webkit_rendering.applied {
        let applied = variables
            .iter()
            .map(|variable| format!("{variable}=1"))
            .collect::<Vec<_>>()
            .join(" ");
        info!("{reason}; set {applied} for WebKitGTK compatibility");
    }
    #[cfg(target_os = "linux")]
    {
        for note in &gpu_notes {
            info!("{note}");
        }
        if let Some(reason) = &gpu_child.fallback {
            warn!("GPU rendering fell back to the CPU path after a launch crash ({reason})");
        }
        let (major, minor, micro) = webkit_rendering.webkit_version;
        info!(
            "GPU rendering: setting={} path={} reason={} webkit={major}.{minor}.{micro} env_override={} flag={} supervised={} hardware_gl={} cpu_painting={}",
            gpu_setting.as_str(),
            if webkit_rendering.gpu_path.is_some() { "gpu" } else { "default-or-cpu" },
            webkit_rendering
                .gpu_path
                .or(webkit_rendering.applied.map(|(_, reason)| reason))
                .unwrap_or("WebKit defaults"),
            webkit_rendering.env_override.unwrap_or("none"),
            gpu_fallback_active,
            gpu_child.supervised,
            match webkit_rendering.hardware_gl {
                Some(true) => "true",
                Some(false) => "false",
                None => "unchecked",
            },
            webkit_rendering.cpu_painting,
        );
        info!(
            "WebKit memory pressure monitor: {}",
            memory_pressure_monitor.as_str()
        );
    }
    #[cfg(windows)]
    if gpu_setting == gpu_rendering::GpuRendering::Off {
        info!("GPU rendering: setting=off; WebView2 starts with --disable-gpu");
    }
    let nvidia_launch = nvidia_video_memory::apply_at_launch(config_dir.as_deref());
    windows_job::initialize();

    extend_csp_with_hf_endpoints(&mut context);
    // Restore while hidden, else the 760x560 setup size overwrites the saved layout.
    let restore_initial_layout = dirs::config_dir().is_some_and(|dir| {
        app_layout::should_restore_initial_window_state(
            &dir.join(&context.config().identifier),
            tauri_plugin_window_state::DEFAULT_FILENAME,
        )
    });
    info!("Native saved app layout restore enabled: {restore_initial_layout}");
    let mut window_state = tauri_plugin_window_state::Builder::new()
        .with_state_flags(StateFlags::SIZE | StateFlags::POSITION | StateFlags::MAXIMIZED);
    if !restore_initial_layout {
        window_state = window_state.skip_initial_state("main");
    }

    let builder = tauri::Builder::default();
    #[cfg(target_os = "macos")]
    let builder = builder.on_web_content_process_terminate(renderer_recovery::web_content_terminated);
    builder
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main_window(app);
        }))
        .plugin(webview_cache_plugin())
        .plugin(browser_webview::page_guard_plugin())
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            Some(AUTOSTART_ARGS.to_vec()),
        ))
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(window_state.build())
        .manage(app_layout::NativeLayoutRestored(
            std::sync::atomic::AtomicBool::new(restore_initial_layout),
        ))
        .on_page_load(stop_speech_on_main_page_load)
        .manage(diagnostics::new_diagnostics_state())
        .manage(install::new_install_state())
        .manage(new_training_activity_state())
        .manage(new_renderer_activity_state())
        .manage(native_intents::new_native_intake_state())
        .manage(new_backend_state())
        .manage(process::new_shutdown_flag())
        .manage(update::new_update_state())
        .manage(desktop_updater::new_desktop_update_state())
        .manage(new_close_to_tray_state())
        .manage(renderer_recovery::RendererRecovery::default())
        .manage(gpu_launch)
        .manage(spellcheck_launch)
        .manage(nvidia_launch)
        .manage(native_file_dialogs::ChatImportRegistry::default())
        .manage(elevated_file_picker::ElevatedPickRegistry::default())
        .manage(native_file_dialogs::ChatImportBatchRegistry::default())
        .manage(native_file_dialogs::NativeSaveRegistry::default())
        .manage(browser_webview::new_browser_views())
        .manage(browser_webview::new_browser_capture_rules())
        .manage(browser_downloads::new_browser_downloads())
        .invoke_handler(|invoke| {
            if invoke.message.webview().label() != "main" || invoke.message.webview().window().label() != "main" {
                invoke.resolver.reject("Unsloth commands are only available to the main webview");
                return true;
            }
            let handler: fn(tauri::ipc::Invoke<tauri::Wry>) -> bool = tauri::generate_handler![
            app_menu::set_app_menu_actions,
            appimage_webkit::missing_media_codec_packages,
            #[cfg(windows)]
            window_visibility::main_window_covered,
            #[cfg(target_os = "linux")]
            linux_speech::linux_system_voice_available,
            #[cfg(target_os = "linux")]
            linux_speech::start_linux_system_voice,
            #[cfg(target_os = "linux")]
            linux_speech::stop_linux_system_voice,
            browser_webview::browser_view_supported,
            browser_webview::browser_view_show,
            browser_webview::browser_view_open_background,
            browser_webview::browser_view_navigate,
            browser_webview::browser_view_grant,
            browser_webview::browser_view_action,
            browser_webview::browser_view_zoom,
            browser_webview::browser_view_find,
            browser_webview::browser_view_annotate,
            browser_webview::browser_view_agent,
            browser_webview::browser_view_eval,
            browser_webview::browser_view_close,
            browser_webview::browser_view_clear_data,
            browser_webview::browser_capture_rules_set,
            browser_adblock::browser_adblock_set,
            browser_webview::browser_view_mute,
            browser_webview::browser_view_layered,
            browser_webview::browser_view_input,
            browser_capture::browser_capture,
            browser_downloads::browser_download_save,
            browser_downloads::browser_download_reveal,
            browser_downloads::browser_download_open,
            browser_downloads::browser_download_exists,
            browser_downloads::browser_download_forget,
            browser_downloads::browser_download_decide,
            browser_downloads::browser_download_folder,
            browser_downloads::browser_download_folder_pick,
            browser_downloads::browser_download_folder_reset,
            browser_open_with::browser_file_local_copy,
            browser_open_with::browser_file_apps,
            browser_open_with::browser_file_open,
            browser_open_with::browser_file_path,
            browser_open_with::browser_file_reveal,
            browser_capture::browser_view_print,
            set_training_active,
            set_renderer_activity,
            app_layout::has_initialized_app_window_layout,
            app_layout::mark_app_window_layout_initialized,
            app_layout::reset_app_window_layout_initialized,
            app_layout::take_native_layout_restored,
            commands::check_install_status,
            studio_home::studio_install_location,
            studio_home::choose_studio_install_location,
            studio_home::reset_studio_install_location,
            commands::desktop_preflight,
            commands::start_install,
            commands::start_server,
            commands::start_managed_server,
            commands::stop_server,
            commands::check_health,
            commands::check_backend_present,
            commands::check_backend_is_gone,
            commands::get_server_logs,
            commands::open_logs_dir,
            commands::open_models_dir,
            commands::attached_update_blocker,
            commands::confirm_backend_update,
            commands::start_backend_update,
            commands::start_managed_repair,
            commands::native_path_leases_usable,
            commands::cancel_pending_elevation,
            commands::install_system_packages,
            long_paths::windows_long_paths_status,
            long_paths::enable_windows_long_paths,
            desktop_auth::desktop_auth,
            desktop_auth::desktop_mark_signed_out,
            desktop_auth::desktop_clear_signed_out,
            desktop_update_policy::check_desktop_manual_update,
            desktop_update_policy::desktop_update_policy,
            desktop_updater::check_desktop_update,
            desktop_updater::download_desktop_update,
            desktop_updater::install_desktop_update,
            desktop_updater::desktop_update_bundle_status,
            desktop_updater::desktop_update_cleanup_armed,
            desktop_updater::resume_desktop_update_cleanup,
            diagnostics::collect_support_diagnostics,
            native_clipboard::read_native_clipboard_files,
            native_clipboard::read_native_clipboard_png,
            native_file_dialogs::save_native_file,
            native_file_dialogs::begin_native_file_save,
            native_file_dialogs::append_native_file_save_chunk,
            native_file_dialogs::finish_native_file_save,
            native_file_dialogs::cancel_native_file_save,
            native_file_dialogs::save_native_file_from_url,
            native_file_dialogs::finish_native_file_save_from_url,
            native_file_dialogs::pick_native_download_directory,
            native_file_dialogs::save_native_file_in_directory,
            native_file_dialogs::release_native_download_directory,
            native_file_dialogs::download_logs_to_downloads,
            native_file_dialogs::pick_native_chat_import,
            native_file_dialogs::read_native_chat_import_chunk,
            native_file_dialogs::pick_native_chat_import_batch,
            native_file_dialogs::open_native_chat_import_batch_file,
            native_file_dialogs::release_native_chat_import_batch,
            native_file_dialogs::pick_native_training_config,
            elevated_file_picker::desktop_file_picker_elevated,
            elevated_file_picker::pick_elevated_files,
            elevated_file_picker::read_elevated_file,
            native_intents::drain_native_intents,
            native_intents::register_native_model_path,
            native_intents::register_native_attachment_path,
            native_intents::register_native_dataset_path,
            native_intents::read_native_attachment_file,
            native_intents::pick_native_model,
            native_intents::pick_hugging_face_cache_dir,
            native_intents::pick_native_model_folder,
            native_intents::pick_native_document_folder,
            native_intents::consume_native_path_token,
            native_intents::register_artifact_path,
            native_intents::reveal_path_token,
            native_intents::open_path_token,
            webview_permissions::reset_microphone_permission,
            webview_permissions::microphone_permission_state,
            webview_permissions::set_microphone_permission,
            has_saved_window_state,
            was_launched_hidden,
            mark_in_app_relaunch,
            gpu_rendering::get_gpu_rendering,
            gpu_rendering::set_gpu_rendering,
            native_vibrancy::set_native_vibrancy,
            relaunch_to_apply_gpu_rendering,
            spellcheck_language::get_spellcheck_language,
            spellcheck_language::set_spellcheck_language,
            nvidia_video_memory::get_nvidia_video_memory,
            nvidia_video_memory::set_nvidia_video_memory,
            desktop_port_setting::get_desktop_port,
            desktop_port_setting::set_desktop_port,
            renderer_ready,
            clear_in_app_relaunch,
            reveal_main_window,
            get_close_to_tray,
            set_close_to_tray,
            keep_awake::get_keep_awake,
            keep_awake::set_keep_awake,
            get_launch_at_login,
            set_launch_at_login,
            get_tray_icon_visible,
            set_tray_icon_visible,
            get_hide_from_dock,
            set_hide_from_dock,
            set_tray_server_status,
            voice_typing::voice_typing_info,
            grammar::fix_grammar,
            voice_typing::voice_typing_configure,
            voice_typing::voice_typing_suspend_shortcut,
            voice_typing::voice_typing_hud_state,
            voice_typing::voice_typing_hud_level,
            voice_typing::voice_typing_hud_prewarm,
            voice_typing::voice_typing_cancel,
            voice_typing::voice_typing_set_audio_mute,
            voice_typing::paste::voice_typing_insert,
            ];
            handler(invoke)
        })
        .setup(|app| {
            #[cfg(target_os = "linux")]
            app.manage(std::sync::Mutex::new(linux_speech::Playback::default()));
            // Resolve here, before any window path can ask: this consumes the relaunch marker.
            let launched_hidden = was_launched_hidden(app.handle().clone());
            #[cfg(not(target_os = "macos"))]
            let _ = launched_hidden;
            #[cfg(target_os = "macos")]
            // Without a menu bar icon the Dock icon is the only way back to a hidden start.
            if launched_hidden && stored_tray_icon_visible_preference(app.handle()) {
                app.set_activation_policy(tauri::ActivationPolicy::Accessory);
            }

            initialize_close_to_tray(app.handle());
            browser_adblock::init(app.handle());
            keep_awake::initialize(app.handle());
            #[cfg(target_os = "linux")]
            {
                let handle = app.handle().clone();
                linux_gpu_supervisor::start_control_reader(move || {
                    // A control close after a native signal is a duplicate shutdown request.
                    if UNIX_TERMINATION_REQUESTED.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    info!("GPU rendering supervisor asked the app to exit");
                    let handle = handle.clone();
                    let _ = std::thread::Builder::new()
                        .name("supervisor-termination".to_string())
                        .spawn(move || {
                            cleanup_child_processes(&handle);
                            handle.exit(128 + libc::SIGTERM);
                        });
                });
                #[cfg(debug_assertions)]
                linux_gpu_supervisor::maybe_simulate_error71();
            }
            reconcile_autostart_entry(app.handle());
            if let Err(error) = process::with_studio_runtime_launch_guard(|| {
                staged_update::reconcile_legacy_at_launch(&diagnostics::studio_dir());
                Ok(())
            }) {
                warn!("Legacy staged update cleanup deferred: {error}");
            }
            if let Err(error) = desktop_backend_owner::ensure_installed_studio_root_id() {
                warn!("Desktop backend ownership id unavailable: {error}");
            }
            // After the staged-update reconcile, so the preflight's `-h` overlaps the webview load.
            preflight::start_launch_cli_probe();
            #[cfg(any(target_os = "linux", all(debug_assertions, windows)))]
            {
                use tauri_plugin_deep_link::DeepLinkExt;
                if let Err(error) = app.deep_link().register_all() {
                    warn!("Failed to register deep-link handlers: {error}");
                }
            }
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            setup_custom_titlebar(app)?;
            #[cfg(target_os = "linux")]
            setup_linux_media_permissions(app)?;
            #[cfg(target_os = "linux")]
            keep_resizable_across_first_configure(app)?;
            #[cfg(all(windows, not(debug_assertions)))]
            setup_windows_browser_guards(app)?;
            #[cfg(any(target_os = "linux", windows))]
            renderer_recovery::install(app)?;
            #[cfg(windows)]
            window_visibility::install(app)?;
            #[cfg(target_os = "macos")]
            {
                setup_quit_menu(app)?;
                setup_terminate_interception(app);
            }
            if appimage_webkit::tray_available() {
                setup_tray(app)?;
            } else {
                warn!(
                    "System tray unavailable. Install libayatana-appindicator \
                     (libayatana-appindicator3-1 on Debian/Ubuntu) to enable it. \
                     Closing the window will quit Unsloth."
                );
            }
            // The in-app microphone dialog is the only consent prompt; the WebView2
            // gate answers every engine request from the stored answer.
            webview_permissions::init(app.handle());
            // Resident global-shortcut poll for system-wide voice typing; the
            // overlay window is created on first use.
            voice_typing::init(app.handle());
            // Warm the on-device grammar linter off the UI thread.
            grammar::init();
            #[cfg(unix)]
            setup_unix_termination_signals(app)?;
            Ok(())
        })
        .on_webview_event(|webview, event| {
            // The multi-webview runtime delivers OS drops to the webview, not the window.
            // Browser page drops must not authorize paths for Studio's native intake.
            if webview.label() == "main" {
                if let tauri::WebviewEvent::DragDrop(tauri::DragDropEvent::Drop { paths, .. }) =
                    event
                {
                    webview
                        .state::<native_intents::NativeIntakeState>()
                        .note_dropped_paths(paths);
                }
            }
        })
        .on_window_event(|window, event| {
            if window.label() == "main" {
                match event {
                    tauri::WindowEvent::Focused(focused) => {
                        browser_webview::window_changed(window.app_handle(), Some(*focused))
                    }
                    tauri::WindowEvent::Resized(_) => {
                        browser_webview::window_changed(window.app_handle(), None)
                    }
                    _ => {}
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                // Never close directly: the only window, so closing exits before the reap.
                api.prevent_close();
                let close_to_tray = window.state::<CloseToTrayState>().0.load(Ordering::SeqCst);
                match main_window_close_action(close_to_tray) {
                    MainWindowCloseAction::Hide => {
                        let _ = window.hide();
                        browser_webview::window_changed(window.app_handle(), None);
                        #[cfg(target_os = "macos")]
                        if should_hide_dock_icon_with_window(window.app_handle()) {
                            let _ = window
                                .app_handle()
                                .set_activation_policy(tauri::ActivationPolicy::Accessory);
                        }
                    }
                    MainWindowCloseAction::Quit => request_quit(window.app_handle()),
                }
            }
        })
        .build(context)
        .expect("error while building tauri application")
        .run(|app, event| match event {
            #[cfg(target_os = "macos")]
            tauri::RunEvent::Reopen {
                has_visible_windows: false,
                ..
            } => show_main_window(app),
            #[cfg(target_os = "linux")]
            tauri::RunEvent::ExitRequested { .. } => {
                // window-state only saves windows with one webview; detach browser tabs first.
                browser_webview::close_all(app);
            }
            tauri::RunEvent::Exit => {
                // Safety net for framework-driven exits; blocks the event loop until another cleanup path
                // finishes (about 15s worst case on Unix, 18s on Windows).
                #[cfg(target_os = "macos")]
                macos_tray::remove_appearance_observer();

                cleanup_child_processes(app);
            }
            _ => {}
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_first_native_signal_joins_a_supervisor_shutdown_and_only_a_repeat_forces_exit() {
        // Native signal alone: the first cleans up, the second forces exit.
        let (native, requested) = (AtomicBool::new(false), AtomicBool::new(false));
        assert_eq!(
            native_termination(&native, &requested),
            NativeTermination::StartCleanup
        );
        assert_eq!(
            native_termination(&native, &requested),
            NativeTermination::ForceExit
        );

        // The supervisor asked first (pkill or a session stop reaching both processes).
        let (native, requested) = (AtomicBool::new(false), AtomicBool::new(true));
        assert_eq!(
            native_termination(&native, &requested),
            NativeTermination::JoinCleanup
        );
        assert_eq!(
            native_termination(&native, &requested),
            NativeTermination::ForceExit
        );
    }

    #[test]
    fn log_file_rotates_mid_session_and_keeps_one_generation() {
        let directory = tempfile::tempdir().unwrap();
        let log_path = directory.path().join("tauri.log");
        let rotated_path = directory.path().join("tauri.log.1");

        let mut file = RotatingLogFile::open(log_path.clone(), rotated_path.clone(), 8).unwrap();
        file.write_all(b"aaaaaaaaaa").unwrap();
        file.flush().unwrap();
        // The threshold is checked before a write, so the crossing line is written whole.
        assert!(!rotated_path.exists());

        file.write_all(b"bbbb").unwrap();
        file.flush().unwrap();
        assert_eq!(fs::read_to_string(&rotated_path).unwrap(), "aaaaaaaaaa");
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "bbbb");

        file.write_all(b"cccccccccc").unwrap();
        file.write_all(b"dddd").unwrap();
        file.flush().unwrap();
        assert_eq!(fs::read_to_string(&rotated_path).unwrap(), "bbbbcccccccccc");
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "dddd");
    }

    #[test]
    fn connect_sources_appended_after_existing_directive() {
        let mut policy = "default-src 'self'; connect-src 'self' https://huggingface.co; img-src 'self' data:".to_string();
        assert!(append_connect_sources(
            &mut policy,
            &["https://hf-mirror.com".to_string(), "https://ds.example.com".to_string()],
        ));
        assert_eq!(
            policy,
            "default-src 'self'; connect-src 'self' https://huggingface.co https://hf-mirror.com https://ds.example.com; img-src 'self' data:",
        );
    }

    #[test]
    fn already_listed_sources_are_not_duplicated() {
        let mut policy = "connect-src 'self' https://huggingface.co".to_string();
        assert!(append_connect_sources(&mut policy, &["https://huggingface.co".to_string()]));
        assert_eq!(policy, "connect-src 'self' https://huggingface.co");
    }

    #[test]
    fn policy_without_connect_src_is_left_untouched() {
        let mut policy = "default-src 'self'; img-src 'self' data:".to_string();
        assert!(!append_connect_sources(&mut policy, &["https://hf-mirror.com".to_string()]));
        assert_eq!(policy, "default-src 'self'; img-src 'self' data:");
    }

    #[test]
    fn hostname_containing_directive_name_cannot_match() {
        let mut policy = "connect-src 'self'; img-src connect-src.evil.com".to_string();
        assert!(append_connect_sources(&mut policy, &["https://hf-mirror.com".to_string()]));
        assert_eq!(policy, "connect-src 'self' https://hf-mirror.com; img-src connect-src.evil.com");
    }

    #[test]
    fn a_path_prefixed_mirror_is_reduced_to_its_origin() {
        assert_eq!(csp_origin_of("https://hub.internal/hf"), "https://hub.internal");
        assert_eq!(
            csp_origin_of("https://hub.internal:8443/hf/v2"),
            "https://hub.internal:8443"
        );
        assert_eq!(csp_origin_of("https://hf-mirror.com"), "https://hf-mirror.com");
        assert_eq!(csp_origin_of("http://localhost:8080"), "http://localhost:8080");
    }

    #[test]
    fn a_plain_https_origin_is_a_usable_csp_source() {
        assert!(is_usable_csp_source("https://hf-mirror.com"));
        assert!(is_usable_csp_source("http://localhost:8080"));
        assert!(is_usable_csp_source("https://hub.internal:8443/hf"));
    }

    #[test]
    fn an_endpoint_that_could_forge_a_directive_is_rejected() {
        for hostile in [
            "https://hf-mirror.com; script-src *",
            "https://hf-mirror.com *",
            "https://hf-mirror.com\nscript-src *",
            "https://hf-mirror.com\r\nscript-src *",
            "https://hf-mirror.com\tfoo",
            "https://hf-mirror.com,https://evil.com",
            "https://hf-mirror.com'",
        ] {
            assert!(!is_usable_csp_source(hostile), "should reject {hostile:?}");
        }
    }

    #[test]
    fn a_non_http_or_hostless_endpoint_is_rejected() {
        for bad in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,x",
            "ftp://hf-mirror.com",
            "https://",
            "https://user:pass@hf-mirror.com",
            "https://hf-mirror.com?x=1",
            "https://hf-mirror.com#f",
            "https://javascript:alert(1)",
            "https://hf-mirror.com:",
            "https://hf-mirror.com:80x",
            "https://*",
            "https://*.evil.com",
        ] {
            assert!(!is_usable_csp_source(bad), "should reject {bad:?}");
        }
    }

    #[test]
    fn plain_http_is_loopback_only() {
        assert!(is_usable_csp_source("http://127.0.0.1:9700"));
        assert!(is_usable_csp_source("http://localhost:8080"));
        assert!(is_usable_csp_source("http://127.1.2.3"));
        assert!(!is_usable_csp_source("http://192.168.1.10:8080"));
        assert!(!is_usable_csp_source("http://hf-mirror.com"));
        assert!(!is_usable_csp_source("http://10.0.0.5:8080"));
        assert!(is_usable_csp_source("https://192.168.1.10:8080"));
        assert!(is_usable_csp_source("https://hf-mirror.com"));
    }

    #[test]
    fn csp_sources_are_normalised_and_deduplicated() {
        let sources = csp_sources_from(vec![
            "https://hf-mirror.com".to_string(),
            "HTTPS://hf-mirror.com/".to_string(),
            "hf-mirror.com".to_string(),
            "  ".to_string(),
            "http://192.168.1.10".to_string(),
            "https://ds.internal/hf".to_string(),
        ]);
        assert_eq!(sources, vec!["https://hf-mirror.com", "https://ds.internal"]);
    }

    #[test]
    fn a_unicode_host_is_refused_and_its_punycode_form_is_not() {
        assert!(!is_usable_csp_source("https://例子.测试"));
        assert!(is_usable_csp_source("https://xn--fsqu00a.xn--0zwm56d"));
    }

    #[test]
    fn every_ipv6_loopback_spelling_is_recognised_and_compressed() {
        assert!(is_usable_csp_source("http://[0:0:0:0:0:0:0:1]:9700"));
        assert!(is_usable_csp_source("http://[::1]:9700"));
        assert!(is_usable_csp_source("http://127.9.9.9"));
        assert!(!is_usable_csp_source("http://[2001:db8::1]:9700"));
        assert_eq!(
            csp_origin_of("http://[0:0:0:0:0:0:0:1]:9700"),
            "http://[::1]:9700"
        );
        assert_eq!(csp_origin_of("http://[0:0:0:0:0:0:0:1]"), "http://[::1]");
    }

    #[test]
    fn the_scheme_is_matched_case_insensitively() {
        assert!(is_usable_csp_source("HTTPS://hf-mirror.com"));
        assert!(is_usable_csp_source("Https://hf-mirror.com"));
        assert!(is_usable_csp_source("HTTP://127.0.0.1:9700"));
        assert!(!is_usable_csp_source("HTTP://hf-mirror.com"));
        assert_eq!(csp_origin_of("HTTPS://hf-mirror.com/hf"), "https://hf-mirror.com");
    }

    #[test]
    fn a_loopback_http_mirror_reaches_the_asset_directives_too() {
        let mut policy = "connect-src 'self'; img-src 'self' data: https:; \
media-src 'self' https:"
            .to_string();
        let assets = ["http://127.0.0.1:9700".to_string()];
        assert!(append_sources_to(&mut policy, "img-src", &assets));
        assert!(append_sources_to(&mut policy, "media-src", &assets));
        assert!(policy.contains("img-src 'self' data: https: http://127.0.0.1:9700"));
        assert!(policy.contains("media-src 'self' https: http://127.0.0.1:9700"));
        assert!(policy.contains("connect-src 'self';"));
    }

    #[test]
    fn an_oversized_log_from_a_previous_session_rotates_on_the_first_write() {
        let directory = tempfile::tempdir().unwrap();
        let log_path = directory.path().join("tauri.log");
        let rotated_path = directory.path().join("tauri.log.1");
        fs::write(&log_path, b"stale-and-oversized").unwrap();

        let mut file = RotatingLogFile::open(log_path.clone(), rotated_path.clone(), 8).unwrap();
        file.write_all(b"fresh").unwrap();
        file.flush().unwrap();

        assert_eq!(
            fs::read_to_string(&rotated_path).unwrap(),
            "stale-and-oversized"
        );
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "fresh");
    }

    #[test]
    fn hidden_login_requires_a_tray() {
        assert!(!should_start_hidden(true, false, false));
        assert!(should_start_hidden(true, false, true));
        assert!(!should_start_hidden(true, true, true));
        assert!(!should_start_hidden(false, false, true));
    }

    #[test]
    fn hidden_flag_scan_tolerates_non_unicode_args() {
        use std::ffi::OsString;
        #[cfg(unix)]
        use std::os::unix::ffi::OsStringExt;

        #[cfg(unix)]
        let args: Vec<OsString> = vec![
            OsString::from_vec(b"/opt/\xff\xfe/Unsloth".to_vec()),
            OsString::from("--hidden"),
        ];
        #[cfg(not(unix))]
        let args: Vec<OsString> = vec![OsString::from("Unsloth.exe"), OsString::from("--hidden")];

        assert!(args.iter().any(|arg| arg == OsStr::new("--hidden")));
        assert!(!args[..1].iter().any(|arg| arg == OsStr::new("--hidden")));
    }

    #[test]
    fn relaunch_marker_is_consumed_by_the_next_start() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!take_in_app_relaunch_marker(dir.path()));

        write_in_app_relaunch_marker(dir.path()).unwrap();
        assert!(take_in_app_relaunch_marker(dir.path()));
        assert!(!take_in_app_relaunch_marker(dir.path()));
        assert!(!in_app_relaunch_marker_path(dir.path()).exists());
    }

    #[test]
    fn close_to_tray_preference_defaults_off_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();

        assert!(!read_close_to_tray_preference(dir.path()));
        write_close_to_tray_preference(dir.path(), false).unwrap();
        assert!(!read_close_to_tray_preference(dir.path()));
        write_close_to_tray_preference(dir.path(), true).unwrap();
        assert!(read_close_to_tray_preference(dir.path()));
    }

    #[test]
    fn invalid_close_to_tray_preference_falls_back_to_disabled() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(close_to_tray_preference_path(dir.path()), b"maybe\n").unwrap();

        assert!(!read_close_to_tray_preference(dir.path()));
    }

    #[test]
    fn tray_icon_visible_preference_defaults_on_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();

        assert!(read_tray_icon_visible_preference(dir.path()));
        write_tray_icon_visible_preference(dir.path(), false).unwrap();
        assert!(!read_tray_icon_visible_preference(dir.path()));
        write_tray_icon_visible_preference(dir.path(), true).unwrap();
        assert!(read_tray_icon_visible_preference(dir.path()));
    }

    #[test]
    fn hide_from_dock_preference_defaults_off_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();

        assert!(!read_hide_from_dock_preference(dir.path()));
        write_hide_from_dock_preference(dir.path(), true).unwrap();
        assert!(read_hide_from_dock_preference(dir.path()));
        fs::write(hide_from_dock_preference_path(dir.path()), b"maybe\n").unwrap();
        assert!(!read_hide_from_dock_preference(dir.path()));
    }

    #[test]
    fn dock_icon_is_only_hidden_while_the_menu_bar_icon_is_shown() {
        assert!(hide_dock_icon_with_window(true, true));
        assert!(!hide_dock_icon_with_window(true, false));
        assert!(!hide_dock_icon_with_window(false, true));
        assert!(!hide_dock_icon_with_window(false, false));
    }

    #[test]
    fn invalid_tray_icon_visible_preference_falls_back_to_visible() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(tray_icon_visible_preference_path(dir.path()), b"maybe\n").unwrap();

        assert!(read_tray_icon_visible_preference(dir.path()));
    }

    #[test]
    fn launch_at_login_preference_round_trips_and_starts_with_no_record() {
        let dir = tempfile::tempdir().unwrap();

        assert_eq!(read_launch_at_login_preference(dir.path()), None);
        write_launch_at_login_preference(dir.path(), true).unwrap();
        assert_eq!(read_launch_at_login_preference(dir.path()), Some(true));
        write_launch_at_login_preference(dir.path(), false).unwrap();
        assert_eq!(read_launch_at_login_preference(dir.path()), Some(false));
    }

    #[test]
    fn an_unreadable_launch_at_login_preference_restores_nothing() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(launch_at_login_preference_path(dir.path()), b"maybe\n").unwrap();

        assert_eq!(read_launch_at_login_preference(dir.path()), None);
        assert!(!should_restore_autostart_entry(None, false, false));
    }

    #[test]
    fn only_a_deleted_entry_with_a_stored_yes_is_restored() {
        assert!(should_restore_autostart_entry(Some(true), false, false));

        assert!(!should_restore_autostart_entry(Some(true), true, true));
        assert!(!should_restore_autostart_entry(Some(true), false, true));
        assert!(!should_restore_autostart_entry(None, false, false));
        assert!(!should_restore_autostart_entry(Some(false), false, false));
        assert!(!should_restore_autostart_entry(Some(true), true, false));
    }

    #[test]
    fn startup_approved_bytes_are_read_from_the_state_byte() {
        assert!(!startup_approved_disabled(&[
            0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]));
        assert!(startup_approved_disabled(&[
            0x03, 0, 0, 0, 0x1e, 0x38, 0x9f, 0x4c, 0x7d, 0x2a, 0xdb, 0x01
        ]));
        assert!(!startup_approved_disabled(&[
            0x06, 0, 0, 0, 0x1e, 0x38, 0x9f, 0x4c, 0x7d, 0x2a, 0xdb, 0x01
        ]));
        assert!(!startup_approved_disabled(&[0x02, 0, 0, 0]));
        assert!(!startup_approved_disabled(&[]));
    }

    #[test]
    fn windows_autostart_entry_is_written_for_the_current_user() {
        let exe = r"C:\Users\A B\AppData\Local\Unsloth\unsloth.exe";
        let builder = windows_autostart_builder("Unsloth", exe);
        assert_eq!(
            builder.windows_enable_mode,
            auto_launch::WindowsEnableMode::CurrentUser
        );
        assert_eq!(builder.app_name.as_deref(), Some("Unsloth"));
        assert_eq!(builder.app_path.as_deref(), Some(exe));
        assert_eq!(builder.args, Some(vec!["--hidden".to_string()]));
        assert_eq!(
            quoted_windows_run_command(&format!("{exe} --hidden")).as_deref(),
            Some(format!("\"{exe}\" --hidden").as_str())
        );
    }

    /// Real registry: `Dynamic` writes HKLM when elevated; ours writes HKCU only and clears HKLM.
    #[cfg(windows)]
    #[test]
    fn windows_enable_writes_hkcu_and_clears_a_legacy_hklm_value() {
        use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_QUERY_VALUE, KEY_SET_VALUE};
        use winreg::RegKey;
        const RUN: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Run";
        let name = format!("Unsloth autostart test {}", std::process::id());
        let exe = std::env::current_exe().unwrap().display().to_string();
        let has = |hive, name: &str| {
            RegKey::predef(hive)
                .open_subkey_with_flags(RUN, KEY_QUERY_VALUE)
                .and_then(|key| key.get_value::<String, _>(name))
                .is_ok()
        };
        let elevated = RegKey::predef(HKEY_LOCAL_MACHINE)
            .open_subkey_with_flags(RUN, KEY_SET_VALUE)
            .is_ok();
        // Hosted runners are elevated; without that the HKLM half below would pass untested.
        if std::env::var_os("GITHUB_ACTIONS").is_some() {
            assert!(elevated, "CI runner is not elevated");
        }
        if elevated {
            let dynamic = auto_launch::AutoLaunchBuilder::new()
                .set_app_name(&name)
                .set_app_path(&exe)
                .set_args(AUTOSTART_ARGS)
                .build()
                .unwrap();
            dynamic.enable().unwrap();
            assert!(has(HKEY_LOCAL_MACHINE, &name));
        }
        for _ in 0..2 {
            enable_windows_autostart(&name, &exe).unwrap();
            assert!(has(HKEY_CURRENT_USER, &name));
            assert!(!has(HKEY_LOCAL_MACHINE, &name));
        }
        let launcher = windows_autostart_builder(&name, &exe).build().unwrap();
        launcher.disable().unwrap();
        assert!(!has(HKEY_CURRENT_USER, &name));
        eprintln!("elevated={elevated}");
    }

    /// A re-enabled entry is present and on, so it is adopted and never restored over.
    #[test]
    fn a_re_enabled_entry_is_not_treated_as_deleted() {
        let re_enabled = [
            0x06, 0, 0, 0, 0x1e, 0x38, 0x9f, 0x4c, 0x7d, 0x2a, 0xdb, 0x01,
        ];
        let disabled = startup_approved_disabled(&re_enabled);

        assert!(!disabled);
        assert!(!should_restore_autostart_entry(Some(true), true, disabled));
    }

    #[test]
    fn enabled_close_to_tray_hides_the_main_window_on_supported_desktops() {
        let expected = if cfg!(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "macos"
        )) {
            MainWindowCloseAction::Hide
        } else {
            MainWindowCloseAction::Quit
        };
        assert_eq!(main_window_close_action(true), expected);

        let disabled_expected = if cfg!(target_os = "macos") {
            MainWindowCloseAction::Hide
        } else {
            MainWindowCloseAction::Quit
        };
        assert_eq!(main_window_close_action(false), disabled_expected);
    }

    #[cfg(target_os = "linux")]
    const BID: &str = "ai.unsloth.studio";

    // Only XDG_DATA_HOME is swapped, under the crate-wide env lock; HOME is left alone.
    #[cfg(target_os = "linux")]
    fn with_xdg_data_home<T>(value: &str, f: impl FnOnce() -> T) -> T {
        // The crate-wide lock: the path policy reads XDG_DATA_HOME when choosing test dirs.
        let _guard = crate::native_path_policy::PROCESS_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let saved = std::env::var_os("XDG_DATA_HOME");
        std::env::set_var("XDG_DATA_HOME", value);
        let out = f();
        match saved {
            Some(v) => std::env::set_var("XDG_DATA_HOME", v),
            None => std::env::remove_var("XDG_DATA_HOME"),
        }
        out
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_relative_xdg_data_home_resolves_like_tauri_does() {
        // dirs drops a relative XDG_DATA_HOME; following one would rm -rf under the working directory.
        let (got, expected) = with_xdg_data_home("reldata", || {
            (
                webview_profile_root(BID),
                dirs::data_local_dir().map(|d| d.join(BID)),
            )
        });
        assert_eq!(got, expected, "diverged from the resolver Tauri uses");
        assert!(
            got.is_none_or(|p| p.is_absolute()),
            "resolved a deletion target relative to the working directory"
        );

        let dir = tempfile::tempdir().unwrap();
        let got = with_xdg_data_home(dir.path().to_str().unwrap(), || webview_profile_root(BID));
        assert_eq!(got, Some(dir.path().join(BID)));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_partial_clear_is_not_stamped_and_retries() {
        let dir = tempfile::tempdir().unwrap();
        let xdg = dir.path().to_str().unwrap();
        let root = dir.path().join(BID);
        fs::create_dir_all(root.join("CacheStorage")).unwrap();
        // A plain file fails remove_dir_all with something other than NotFound, like a locked dir.
        fs::write(root.join("WebKitCache"), b"still open").unwrap();

        let lock = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.0"));
        assert!(
            !root.join("CacheStorage").exists(),
            "the deletable cache stayed"
        );
        assert!(
            !root.join(".webview-cache-cleared").exists(),
            "stamping a partial clear makes every later launch skip the retry"
        );
        drop(lock);

        fs::remove_file(root.join("WebKitCache")).unwrap();
        fs::create_dir_all(root.join("WebKitCache")).unwrap();
        let lock = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.0"));
        assert!(!root.join("WebKitCache").exists(), "the retry did not run");
        assert!(
            root.join(".webview-cache-cleared").exists(),
            "the retry did not stamp"
        );
        drop(lock);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_live_instance_lock_excludes_a_duplicate_launch() {
        let dir = tempfile::tempdir().unwrap();
        let xdg = dir.path().to_str().unwrap();
        let root = dir.path().join(BID);
        fs::create_dir_all(root.join("WebKitCache")).unwrap();

        let live = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.0"));
        assert!(live.is_some(), "the clearing instance must get the lock");
        assert!(
            !root.join("WebKitCache").exists(),
            "the first launch did not clear"
        );

        fs::create_dir_all(root.join("WebKitCache")).unwrap();
        let second = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.1"));
        assert!(second.is_none(), "a duplicate launch took the lock");
        assert!(
            root.join("WebKitCache").exists(),
            "deleted a live instance's cache"
        );

        drop(live);

        fs::create_dir_all(root.join("WebKitCache")).unwrap();
        let stamped = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.0"));
        assert!(
            stamped.is_some(),
            "a stamped launch dropped the profile lock"
        );
        assert!(
            root.join("WebKitCache").exists(),
            "a stamped launch cleared anyway"
        );
        let racer = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.1"));
        assert!(
            racer.is_none(),
            "a newer launch took the lock from a stamped instance"
        );
        assert!(
            root.join("WebKitCache").exists(),
            "deleted a stamped instance's cache"
        );
        drop(stamped);

        let next = with_xdg_data_home(xdg, || clear_webview_caches(BID, "1.0.1"));
        assert!(
            !root.join("WebKitCache").exists(),
            "a released lock still blocked the clear"
        );
        drop(next);
    }

    // One test, not three: the quit coordinator is process-global and cargo tests run in parallel.
    #[test]
    fn quit_guard_admits_one_quit_and_always_re_arms() {
        assert!(!lock_quit_confirmation_state().in_progress);

        #[cfg(target_os = "macos")]
        {
            assert!(matches!(
                begin_or_attach_termination(false),
                TerminationConfirmation::Now
            ));
            assert!(!take_pending_termination_reply());
        }

        {
            let first = begin_quit().expect("the first quit must be admitted");
            assert!(
                begin_quit().is_none(),
                "a repeat close must not stack a second confirmation"
            );

            #[cfg(target_os = "macos")]
            {
                assert!(matches!(
                    begin_or_attach_termination(false),
                    TerminationConfirmation::Attached
                ));
                assert!(matches!(
                    begin_or_attach_termination(true),
                    TerminationConfirmation::Duplicate
                ));
                assert!(
                    first.finish(),
                    "finishing must atomically take the attached AppKit reply"
                );
                assert!(!take_pending_termination_reply());
            }

            #[cfg(not(target_os = "macos"))]
            assert!(!first.finish());
        }

        #[cfg(target_os = "macos")]
        {
            let guard = match begin_or_attach_termination(true) {
                TerminationConfirmation::Start(guard) => guard,
                _ => panic!("an idle active state must start its own confirmation"),
            };
            assert!(guard.finish());
            assert!(!lock_quit_confirmation_state().in_progress);
        }

        {
            let _second = begin_quit().expect("cancelling must re-arm the close button");
        }

        let unwound = std::panic::catch_unwind(|| {
            let _guard = begin_quit().expect("admitted");
            #[cfg(target_os = "macos")]
            assert!(matches!(
                begin_or_attach_termination(true),
                TerminationConfirmation::Attached
            ));
            panic!("quit thread unwound");
        });
        assert!(unwound.is_err());
        #[cfg(target_os = "macos")]
        assert!(
            !take_pending_termination_reply(),
            "unwinding must not leave a stale duplicate request"
        );
        assert!(
            begin_quit().is_some(),
            "a panicking quit must release the guard"
        );
    }

    fn record_quit(
        confirmed: bool,
        hides: bool,
        reap: impl FnOnce(),
    ) -> (std::thread::Result<bool>, Vec<&'static str>) {
        let events = std::cell::RefCell::new(Vec::new());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            quit_sequence(
                || confirmed,
                || {
                    events.borrow_mut().push("hide");
                    hides
                },
                || {
                    events.borrow_mut().push("reap");
                    reap();
                },
                || events.borrow_mut().push("show"),
            )
        }));
        (result, events.into_inner())
    }

    #[test]
    fn a_quit_that_reaches_exit_hides_the_window_before_the_reap() {
        let (quitting, events) = record_quit(true, true, || {});

        assert!(quitting.unwrap());
        assert_eq!(
            events,
            ["hide", "reap"],
            "the reap is the whole of the wait, so the window must be gone before it starts"
        );
    }

    #[test]
    fn a_quit_with_no_window_on_screen_still_reaps() {
        let (quitting, events) = record_quit(true, false, || {});

        assert!(quitting.unwrap(), "hiding is presentation, not part of quitting");
        assert_eq!(events, ["hide", "reap"]);
    }

    #[test]
    fn a_declined_quit_never_hides_the_window() {
        let (quitting, events) =
            record_quit(false, true, || panic!("a declined quit must not reap"));

        assert!(!quitting.unwrap(), "a declined confirmation must not reach the exit");
        assert!(
            events.is_empty(),
            "the confirmations are dialogs over the window, and the window question is only \
             worth asking once the quit is committed"
        );
    }

    #[test]
    fn a_panicking_reap_brings_the_hidden_window_back() {
        let (quitting, events) = record_quit(true, true, || panic!("the reap panicked"));

        assert!(quitting.is_err());
        assert_eq!(
            events,
            ["hide", "reap", "show"],
            "a panicking reap leaves the app up, so it cannot stay invisible"
        );
    }

    #[test]
    fn a_panicking_reap_never_shows_a_window_it_did_not_hide() {
        let (quitting, events) = record_quit(true, false, || panic!("the reap panicked"));

        assert!(quitting.is_err());
        assert_eq!(
            events,
            ["hide", "reap"],
            "a tray quit with the window already hidden must not pop it up on unwind"
        );
    }

    #[test]
    fn only_a_window_on_screen_needs_hiding() {
        assert!(main_window_needs_hiding(|| Some(Ok(true))), "minimized counts as visible");
        assert!(!main_window_needs_hiding(|| Some(Ok(false))));
        assert!(
            !main_window_needs_hiding(|| None),
            "a window that does not exist has nothing to hide"
        );
        assert!(
            main_window_needs_hiding(|| Some(Err("no window handle".to_string()))),
            "hiding a hidden window costs nothing, and a frozen window left up is the failure \
             this exists to fix"
        );
    }

    #[test]
    fn autostart_hardening_appends_the_exec_binary_without_args() {
        let entry = "[Desktop Entry]\nType=Application\nExec=/usr/bin/unsloth-studio --hidden\nTerminal=false";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.starts_with(entry));
        assert!(hardened.ends_with("\nTryExec=/usr/bin/unsloth-studio"));
    }

    #[test]
    fn autostart_hardening_quotes_a_binary_path_with_spaces() {
        let entry =
            "[Desktop Entry]\nExec=/home/n/My Apps/Unsloth.AppImage --hidden\nTerminal=false";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.contains("Exec=\"/home/n/My Apps/Unsloth.AppImage\" --hidden\n"));
        assert!(hardened.ends_with("\nTryExec=/home/n/My Apps/Unsloth.AppImage"));
    }

    #[test]
    fn autostart_hardening_escapes_exec_reserved_characters() {
        let entry = "[Desktop Entry]\nExec=/opt/a\"b$c/app --hidden";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.contains(r#"Exec="/opt/a\\"b\\$c/app" --hidden"#));
    }

    #[test]
    fn autostart_hardening_doubles_the_escaping_backslash() {
        let entry = "[Desktop Entry]\nExec=/opt/a b`c$d/app --hidden";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.contains(r#"Exec="/opt/a b\\`c\\$d/app" --hidden"#));
    }

    #[test]
    fn autostart_hardening_escapes_a_literal_backslash_in_both_fields() {
        let entry = "[Desktop Entry]\nExec=/opt/a b\\c/app --hidden";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        // Four in Exec (string rule then quoting rule), two in the plain TryExec.
        assert!(hardened.contains(r#"Exec="/opt/a b\\\\c/app" --hidden"#));
        assert!(hardened.ends_with(r"TryExec=/opt/a b\\c/app"));
    }

    #[test]
    fn autostart_hardening_is_idempotent() {
        let entry = "[Desktop Entry]\nExec=/a --hidden\nTryExec=/a";
        assert!(hardened_autostart_entry(entry).is_none());
    }

    #[test]
    fn autostart_hardening_needs_an_exec_line() {
        assert!(hardened_autostart_entry("[Desktop Entry]\nType=Application").is_none());
    }

    #[test]
    fn exec_quoting_escapes_percent_field_codes() {
        let entry = "[Desktop Entry]\nExec=/home/n/Unsloth%20Studio.AppImage --hidden";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.contains("Exec=/home/n/Unsloth%%20Studio.AppImage --hidden\n"));
        assert!(hardened.ends_with("\nTryExec=/home/n/Unsloth%20Studio.AppImage"));
    }

    #[test]
    fn autostart_disabled_markers_are_detected() {
        assert!(autostart_entry_disabled("[Desktop Entry]\nHidden=true"));
        assert!(autostart_entry_disabled(
            "[Desktop Entry]\nX-GNOME-Autostart-enabled=false"
        ));
        assert!(!autostart_entry_disabled(
            "[Desktop Entry]\nExec=/a --hidden"
        ));
    }

    #[test]
    fn macos_plist_escapes_xml_metacharacters() {
        let plist = macos_launch_agent_plist(
            "Unsloth",
            "/Applications/AI & ML/Unsloth.app/Contents/MacOS/unsloth-studio",
        );
        assert!(plist.contains(
            "<string>/Applications/AI &amp; ML/Unsloth.app/Contents/MacOS/unsloth-studio</string>"
        ));
        assert!(plist.contains("<string>--hidden</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>"));
    }

    #[test]
    fn windows_run_command_quotes_a_spaced_path() {
        let quoted = quoted_windows_run_command(
            r"C:\Users\Jane Doe\AppData\Local\Unsloth\Unsloth.exe --hidden",
        );
        assert_eq!(
            quoted.as_deref(),
            Some(r#""C:\Users\Jane Doe\AppData\Local\Unsloth\Unsloth.exe" --hidden"#),
        );
    }

    #[test]
    fn windows_run_command_leaves_quoted_values_alone() {
        assert!(quoted_windows_run_command(r#""C:\Unsloth\Unsloth.exe" --hidden"#).is_none());
    }

    #[test]
    fn windows_run_command_quotes_a_bare_path() {
        assert_eq!(
            quoted_windows_run_command(r"C:\Unsloth\Unsloth.exe").as_deref(),
            Some(r#""C:\Unsloth\Unsloth.exe""#),
        );
    }

    #[test]
    fn autostart_hardening_keeps_foreign_args_untouched() {
        let entry = "[Desktop Entry]\nExec=/plain/app";
        let hardened = hardened_autostart_entry(entry).expect("guard must be added");
        assert!(hardened.contains("Exec=/plain/app\n"));
        assert!(hardened.ends_with("\nTryExec=/plain/app"));
    }

    // One element per field of RendererActivity, so no kind ships untested.
    fn renderer_activity(state: &RendererActivityState) -> (bool, bool, bool) {
        let activity = state
            .lock()
            .expect("the activity mutex must not be poisoned");
        (
            activity.downloads,
            activity.shell_update,
            activity.unsaved_transcript,
        )
    }

    #[test]
    fn renderer_activity_starts_clear_and_round_trips_each_kind() {
        let state = new_renderer_activity_state();
        assert_eq!(renderer_activity(&state), (false, false, false));

        apply_renderer_activity(&state, "downloads", true);
        assert_eq!(renderer_activity(&state), (true, false, false));
        apply_renderer_activity(&state, "downloads", false);
        assert_eq!(renderer_activity(&state), (false, false, false));

        apply_renderer_activity(&state, "shell_update", true);
        assert_eq!(renderer_activity(&state), (false, true, false));
        apply_renderer_activity(&state, "shell_update", false);
        assert_eq!(renderer_activity(&state), (false, false, false));

        apply_renderer_activity(&state, "unsaved_transcript", true);
        assert_eq!(renderer_activity(&state), (false, false, true));
        apply_renderer_activity(&state, "unsaved_transcript", false);
        assert_eq!(renderer_activity(&state), (false, false, false));
    }

    #[test]
    fn renderer_activity_kinds_are_independent() {
        let state = new_renderer_activity_state();

        apply_renderer_activity(&state, "downloads", true);
        apply_renderer_activity(&state, "shell_update", true);
        apply_renderer_activity(&state, "unsaved_transcript", true);
        assert_eq!(renderer_activity(&state), (true, true, true));

        apply_renderer_activity(&state, "downloads", false);
        assert_eq!(renderer_activity(&state), (false, true, true));

        apply_renderer_activity(&state, "unsaved_transcript", false);
        assert_eq!(renderer_activity(&state), (false, true, false));
    }

    #[test]
    fn renderer_activity_ignores_an_unknown_kind() {
        let state = new_renderer_activity_state();
        apply_renderer_activity(&state, "shell_update", true);

        apply_renderer_activity(&state, "training", true);
        apply_renderer_activity(&state, "", false);
        apply_renderer_activity(&state, "Downloads", true);
        apply_renderer_activity(&state, "unsaved-transcript", true);
        assert_eq!(renderer_activity(&state), (false, true, false));
    }

    #[test]
    fn the_tray_toggle_names_the_action_a_click_would_take() {
        assert_eq!(tray_toggle_label("running"), ("Stop Server", true));
        assert_eq!(tray_toggle_label("stopped"), ("Start Server", true));
        assert_eq!(tray_toggle_label("error"), ("Start Server", true));
        assert_eq!(tray_toggle_label("starting"), ("Starting\u{2026}", false));
    }

    /// Keep this list in step with the BackendStatus union in use-tauri-backend.ts.
    #[test]
    fn a_status_the_tray_cannot_act_on_greys_the_toggle() {
        for status in [
            "checking",
            "not-installed",
            "installing",
            "install-error",
            "needs-elevation",
            "repairing",
            "repair-error",
        ] {
            assert_eq!(
                tray_toggle_label(status),
                ("Start Server", false),
                "{status} offered a click the renderer would drop"
            );
        }
    }

    /// Match the whole string: a prefix or case fold would let "run" offer to stop a stopped server.
    #[test]
    fn an_unrecognised_status_greys_the_toggle_rather_than_guessing() {
        for status in ["", " ", "Running", "RUNNING", "running ", "run", "{}"] {
            assert_eq!(
                tray_toggle_label(status),
                ("Start Server", false),
                "{status:?} was read as a known status"
            );
        }
    }
}
