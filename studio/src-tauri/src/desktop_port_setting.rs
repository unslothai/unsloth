// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

use crate::desktop_port::{is_allowed, launch_saved_port, read_saved_port, PORT_ENV, SETTING_FILE};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use tauri::Manager;

#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DesktopPortStatus {
    /// None is Auto (8888).
    port: Option<u16>,
    env_override: Option<String>,
    restart_required: bool,
}

fn env_override() -> Option<String> {
    let value = std::env::var_os(PORT_ENV)?;
    let value = value.to_string_lossy().trim().to_string();
    (!value.is_empty()).then_some(value)
}

fn status(saved: Option<u16>, launch: Option<u16>, env: Option<String>) -> DesktopPortStatus {
    DesktopPortStatus {
        port: saved,
        restart_required: env.is_none() && saved != launch,
        env_override: env,
    }
}

fn write_saved_port(config_dir: &Path, port: Option<u16>) -> Result<(), String> {
    let path = config_dir.join(SETTING_FILE);
    let result = match port {
        Some(port) => crate::gpu_rendering::write_atomically(&path, format!("{port}\n").as_bytes()),
        None => match fs::remove_file(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        },
    };
    result.map_err(|error| {
        format!(
            "Failed to save the port setting {}: {error}",
            path.display()
        )
    })
}

fn config_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_config_dir()
        .map_err(|error| format!("Could not determine app configuration directory: {error}"))
}

#[tauri::command]
pub fn get_desktop_port(app: tauri::AppHandle) -> Result<DesktopPortStatus, String> {
    Ok(status(
        read_saved_port(&config_dir(&app)?),
        launch_saved_port(),
        env_override(),
    ))
}

/// None goes back to Auto. Applies on the next launch, like the environment variable.
#[tauri::command]
pub fn set_desktop_port(
    app: tauri::AppHandle,
    port: Option<u16>,
) -> Result<DesktopPortStatus, String> {
    if port.is_some_and(|port| !is_allowed(port)) {
        return Err("invalid_port".to_string());
    }
    write_saved_port(&config_dir(&app)?, port)?;
    log::info!("Desktop port setting saved: {port:?}");
    Ok(status(port, launch_saved_port(), env_override()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_round_trips_and_auto_removes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        for _ in 0..2 {
            write_saved_port(dir.path(), Some(19000)).unwrap();
            assert_eq!(read_saved_port(dir.path()), Some(19000));
        }
        for _ in 0..2 {
            write_saved_port(dir.path(), None).unwrap();
            assert!(!dir.path().join(SETTING_FILE).exists());
            assert_eq!(read_saved_port(dir.path()), None);
        }
    }

    #[test]
    fn restart_is_needed_only_when_the_saved_port_differs_from_launch() {
        assert!(!status(None, None, None).restart_required);
        assert!(!status(Some(19000), Some(19000), None).restart_required);
        assert!(status(Some(19000), None, None).restart_required);
        assert!(status(None, Some(19000), None).restart_required);
        assert!(!status(Some(19000), None, Some("9000".into())).restart_required);
    }
}
