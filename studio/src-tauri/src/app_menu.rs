//! The macOS menus. Windows and Linux draw theirs in titlebar-menus.tsx.

#[cfg(target_os = "macos")]
use tauri::{menu::MenuItem, Manager};

/// Event the renderer listens for; the payload is the action name.
#[cfg(target_os = "macos")]
pub const APP_MENU_ACTION_EVENT: &str = "app-menu-action";

#[cfg(target_os = "macos")]
enum Row {
    /// (action, label, accelerator; "" for none)
    Action(&'static str, &'static str, &'static str),
    Separator,
    Submenu(&'static str, &'static [Row]),
}

#[cfg(target_os = "macos")]
const APP_ROWS: &[Row] = &[
    Row::Separator,
    Row::Action("open-settings", "Settings\u{2026}", "CmdOrCtrl+,"),
    Row::Action("check-for-updates", "Check for Updates\u{2026}", ""),
    Row::Action("log-out", "Log Out", ""),
];

#[cfg(target_os = "macos")]
const FILE_ROWS: &[Row] = &[
    Row::Action("new-chat", "New Chat", "CmdOrCtrl+N"),
    Row::Action(
        "new-temporary-chat",
        "New Temporary Chat",
        "CmdOrCtrl+Shift+N",
    ),
    Row::Action("new-project", "New Project\u{2026}", ""),
    Row::Separator,
    Row::Action("open-folder", "Open Folder\u{2026}", "CmdOrCtrl+O"),
    Row::Separator,
];

#[cfg(target_os = "macos")]
const VIEW_ROWS: &[Row] = &[
    Row::Action("toggle-sidebar", "Toggle Sidebar", "CmdOrCtrl+B"),
    Row::Action("toggle-side-panel", "Toggle Side Panel", "Ctrl+Alt+B"),
    Row::Action("new-browser-tab", "New Browser Tab", "CmdOrCtrl+Shift+B"),
    Row::Separator,
    Row::Action("find", "Find", "CmdOrCtrl+F"),
    Row::Separator,
    Row::Action("previous-chat", "Previous Chat", "CmdOrCtrl+Shift+["),
    Row::Action("next-chat", "Next Chat", "CmdOrCtrl+Shift+]"),
    Row::Action("back", "Back", "CmdOrCtrl+["),
    Row::Action("forward", "Forward", "CmdOrCtrl+]"),
    Row::Separator,
    Row::Action("zoom-in", "Zoom In", "CmdOrCtrl+="),
    Row::Action("zoom-out", "Zoom Out", "CmdOrCtrl+-"),
    Row::Action("actual-size", "Actual Size", "CmdOrCtrl+0"),
    Row::Separator,
];

#[cfg(target_os = "macos")]
const GO_ROWS: &[Row] = &[
    Row::Action("go-chat", "Chat", "Ctrl+1"),
    Row::Action("go-projects", "Projects", "Ctrl+2"),
    Row::Action("go-library", "Library", ""),
    Row::Action("go-hub", "Model Hub", "Ctrl+3"),
    Row::Action("go-train", "Train", "Ctrl+4"),
    Row::Action("go-recipes", "Recipes", "Ctrl+5"),
    Row::Action("go-images", "Images", "Ctrl+6"),
    Row::Action("go-video", "Video", "Ctrl+7"),
    Row::Action("go-audio", "Audio", "Ctrl+8"),
    Row::Action("go-export", "Export", "Ctrl+9"),
    Row::Separator,
    Row::Submenu("Settings", SETTINGS_ROWS),
];

/// In the order and with the names of the Settings dialog's tabs.
#[cfg(target_os = "macos")]
const SETTINGS_ROWS: &[Row] = &[
    Row::Action("settings-general", "General", ""),
    Row::Action("settings-profile", "Account", ""),
    Row::Action("settings-appearance", "Appearance", ""),
    Row::Action("settings-resources", "System", ""),
    Row::Action("settings-chat", "Chat", ""),
    Row::Action("settings-personalization", "Personalization", ""),
    Row::Action("settings-import-export", "Import & export", ""),
    Row::Action("settings-data", "Data & Archive", ""),
    Row::Action("settings-sandbox", "Sandbox", ""),
    Row::Action("settings-connectors", "Apps, MCP & Skills", ""),
    Row::Action("settings-api-keys", "API", ""),
    Row::Action("settings-connections", "Model providers", ""),
    Row::Action("settings-remote-lan", "Remote & LAN", ""),
    Row::Action("settings-accounts", "Accounts", ""),
    Row::Action("settings-agents", "Agents", ""),
    Row::Action("settings-voice", "Voice", ""),
    Row::Action("settings-browser", "Browser", ""),
    Row::Action("settings-computer-use", "Computer use", ""),
    Row::Action("settings-characters", "Characters", ""),
    Row::Action("settings-assistants", "Your assistants", ""),
    Row::Action("settings-keyboard-shortcuts", "Shortcuts", ""),
    Row::Action("settings-library", "Library", ""),
    Row::Action("settings-knowledge", "Knowledge", ""),
    Row::Action("settings-debugging", "Logs", ""),
    Row::Action("settings-about", "About", ""),
];

#[cfg(target_os = "macos")]
const HELP_ROWS: &[Row] = &[
    Row::Action("help-documentation", "Documentation", ""),
    Row::Action(
        "help-keyboard-shortcuts",
        "Keyboard Shortcuts",
        "CmdOrCtrl+/",
    ),
    Row::Action("help-whats-new", "What's New", ""),
    Row::Separator,
    Row::Action("help-troubleshooting", "Troubleshooting", ""),
    Row::Action("help-system-status", "System Status", ""),
    Row::Action("help-send-feedback", "Send Feedback", ""),
];

/// Prefixed so they cannot collide with other menu ids.
#[cfg(target_os = "macos")]
const ID_PREFIX: &str = "app-menu:";

/// No accelerator, or it also fires in a focused panel page.
#[cfg(target_os = "macos")]
pub const RELOAD_WINDOW_MENU_ID: &str = "reload-window";

#[cfg(target_os = "macos")]
struct ActionItem {
    action: &'static str,
    item: MenuItem<tauri::Wry>,
    submenu: tauri::menu::Submenu<tauri::Wry>,
    /// muda cannot report the accelerator back.
    accelerator: Option<String>,
    /// In the main window.
    enabled: bool,
}

#[cfg(target_os = "macos")]
pub struct AppMenuActions(std::sync::Mutex<Vec<ActionItem>>);

/// Unsloth rows go above each menu's native items. Help keeps its role so macOS still adds Search.
#[cfg(target_os = "macos")]
pub fn setup_app_menus(
    app: &tauri::App,
    menu: &tauri::menu::Menu<tauri::Wry>,
) -> Result<(), Box<dyn std::error::Error>> {
    use tauri::menu::{MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder};

    let find = |title: &str| -> tauri::Result<Option<(usize, tauri::menu::Submenu<tauri::Wry>)>> {
        Ok(menu
            .items()?
            .into_iter()
            .enumerate()
            .find_map(|(index, item)| {
                let submenu = item.as_submenu()?.clone();
                (submenu.text().ok()? == title).then_some((index, submenu))
            }))
    };
    if let Some((view, _)) = find("View")? {
        menu.insert(&SubmenuBuilder::new(app, "Go").build()?, view + 1)?;
    }

    let mut actions = Vec::new();
    // Named after the app, so found by position.
    if let Some(app_menu) = menu.items()?.first().and_then(|item| item.as_submenu()) {
        let native = app_menu.items()?;
        for item in native.iter().skip(1) {
            app_menu.remove(item)?;
        }
        append_rows(app, app_menu, APP_ROWS, &mut actions)?;
        for item in native.iter().skip(1) {
            app_menu.append(item)?;
        }
    }
    for (title, rows) in [
        ("File", FILE_ROWS),
        ("View", VIEW_ROWS),
        ("Go", GO_ROWS),
        ("Help", HELP_ROWS),
    ] {
        let Some((_, submenu)) = find(title)? else {
            continue;
        };
        let native = submenu.items()?;
        for item in &native {
            submenu.remove(item)?;
        }
        append_rows(app, &submenu, rows, &mut actions)?;
        if title == "View" {
            let reload =
                MenuItemBuilder::with_id(RELOAD_WINDOW_MENU_ID, "Reload Window").build(app)?;
            submenu.append(&reload)?;
            submenu.append(&PredefinedMenuItem::separator(app)?)?;
        }
        if title == "File" {
            // The native close, so Cmd+W still goes through the window's close handling.
            submenu.append(&PredefinedMenuItem::close_window(app, Some("Close"))?)?;
        } else {
            for item in &native {
                submenu.append(item)?;
            }
        }
    }
    app.manage(AppMenuActions(std::sync::Mutex::new(actions)));
    Ok(())
}

#[cfg(target_os = "macos")]
fn append_rows(
    app: &tauri::App,
    submenu: &tauri::menu::Submenu<tauri::Wry>,
    rows: &[Row],
    actions: &mut Vec<ActionItem>,
) -> tauri::Result<()> {
    use tauri::menu::{MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder};

    for row in rows {
        match row {
            Row::Action(action, label, accelerator) => {
                let mut builder =
                    MenuItemBuilder::with_id(format!("{ID_PREFIX}{action}"), *label).enabled(false);
                if !accelerator.is_empty() {
                    builder = builder.accelerator(*accelerator);
                }
                let item = builder.build(app)?;
                submenu.append(&item)?;
                actions.push(ActionItem {
                    action,
                    item,
                    submenu: submenu.clone(),
                    accelerator: (!accelerator.is_empty()).then(|| accelerator.to_string()),
                    enabled: false,
                });
            }
            Row::Separator => submenu.append(&PredefinedMenuItem::separator(app)?)?,
            Row::Submenu(label, rows) => {
                let child = SubmenuBuilder::new(app, *label).build()?;
                append_rows(app, &child, rows, actions)?;
                submenu.append(&child)?;
            }
        }
    }
    Ok(())
}

/// These need shell commands, which chat windows cannot call.
#[cfg(target_os = "macos")]
fn main_only(action: &str) -> bool {
    action.contains("settings") || ["check-for-updates", "log-out", "open-folder"].contains(&action)
}

/// Chat windows cannot report their actions, so all they could take are on while one is in front.
#[cfg(target_os = "macos")]
fn show_enabled(app: &tauri::AppHandle, actions: &[ActionItem]) {
    let in_chat = crate::chat_windows::focused(app).is_some();
    for entry in actions {
        let _ = entry
            .item
            .set_enabled(entry.enabled || (in_chat && !main_only(entry.action)));
    }
}

#[cfg(target_os = "macos")]
pub fn focus_changed(app: &tauri::AppHandle) {
    if let Some(actions) = app.try_state::<AppMenuActions>() {
        if let Ok(actions) = actions.0.lock() {
            show_enabled(app, &actions);
        }
    }
}

#[cfg(target_os = "macos")]
pub fn handle_menu_event(app: &tauri::AppHandle, id: &str) {
    use tauri::Emitter;

    let Some(action) = id.strip_prefix(ID_PREFIX) else {
        return;
    };
    if let Some(window) = crate::chat_windows::focused(app).filter(|_| !main_only(action)) {
        return crate::chat_windows::send(window.as_ref(), APP_MENU_ACTION_EVENT, &action);
    }
    crate::show_main_window(app);
    if let Err(error) = app.emit_to("main", APP_MENU_ACTION_EVENT, action) {
        log::warn!("Could not send menu action {action}: {error}");
    }
}

/// Enable exactly the listed actions and show each one's current chord. No-op without app menus.
#[tauri::command]
pub fn set_app_menu_actions(
    app: tauri::AppHandle,
    enabled: Vec<String>,
    accelerators: std::collections::HashMap<String, Option<String>>,
) {
    #[cfg(target_os = "macos")]
    if let Some(actions) = app.try_state::<AppMenuActions>() {
        let Ok(mut actions) = actions.0.lock() else {
            return;
        };
        for entry in actions.iter_mut() {
            if let Some(wanted) = accelerators.get(entry.action) {
                if *wanted != entry.accelerator {
                    if let Err(error) = set_item_accelerator(&app, entry, wanted.as_deref()) {
                        log::warn!("Could not update the {} shortcut: {error}", entry.action);
                    }
                }
            }
            entry.enabled = enabled.iter().any(|name| name == entry.action);
        }
        show_enabled(&app, &actions);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (app, enabled, accelerators);
}

/// muda's `set_accelerator(None)` leaves the native key equivalent, so clearing swaps in a new item.
#[cfg(target_os = "macos")]
fn set_item_accelerator(
    app: &tauri::AppHandle,
    entry: &mut ActionItem,
    accelerator: Option<&str>,
) -> tauri::Result<()> {
    use tauri::menu::MenuItemBuilder;

    if let Some(accelerator) = accelerator {
        if entry.item.set_accelerator(Some(accelerator)).is_ok() {
            entry.accelerator = Some(accelerator.to_string());
            return Ok(());
        }
    }
    if entry.accelerator.is_none() {
        return Ok(());
    }
    let position = entry
        .submenu
        .items()?
        .iter()
        .position(|item| item.id() == entry.item.id())
        .unwrap_or(0);
    let fresh = MenuItemBuilder::with_id(entry.item.id().clone(), entry.item.text()?)
        .enabled(entry.item.is_enabled()?)
        .build(app)?;
    entry.submenu.remove(&entry.item)?;
    entry.submenu.insert(&fresh, position)?;
    entry.item = fresh;
    entry.accelerator = None;
    Ok(())
}

#[cfg(not(target_os = "macos"))]
#[tauri::command]
pub fn quit_app(app: tauri::AppHandle) {
    crate::request_quit(&app);
}

#[cfg(not(target_os = "macos"))]
#[tauri::command]
pub fn paste_into_main_window(webview: tauri::Webview) -> Result<(), String> {
    webview
        .with_webview(|platform| {
            if let Err(error) = platform_paste(&platform) {
                log::warn!("Could not paste from the menu: {error}");
            }
        })
        .map_err(|error| error.to_string())
}

#[cfg(windows)]
fn platform_paste(platform: &tauri::webview::PlatformWebview) -> windows_core::Result<()> {
    use webview2_com::CallDevToolsProtocolMethodCompletedHandler;
    use windows_core::HSTRING;

    let core = unsafe { platform.controller().CoreWebView2()? };
    let method = HSTRING::from("Input.dispatchKeyEvent");
    // The Paste key, not Ctrl+V: no shortcut can claim it, and only `commands` pastes.
    for params in [
        r#"{"type":"rawKeyDown","key":"Paste","code":"Paste","commands":["paste"]}"#,
        r#"{"type":"keyUp","key":"Paste","code":"Paste"}"#,
    ] {
        let params = HSTRING::from(params);
        let done = CallDevToolsProtocolMethodCompletedHandler::create(Box::new(|result, _| {
            if let Err(error) = result {
                log::warn!("Could not paste from the menu: {error}");
            }
            Ok(())
        }));
        unsafe { core.CallDevToolsProtocolMethod(&method, &params, &done)? };
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn platform_paste(platform: &tauri::webview::PlatformWebview) -> Result<(), String> {
    use webkit2gtk::WebViewExt;

    platform.inner().execute_editing_command("Paste");
    Ok(())
}
