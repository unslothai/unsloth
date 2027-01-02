// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Writes an NVIDIA profile against pooled video memory; it matches every WebKitGTK app of the user by name.

use crate::portable::DesktopPaths;
use log::{info, warn};
use serde::Serialize;
use std::fs;
use std::io::{Error, ErrorKind, Result};
use std::path::{Path, PathBuf};
use tauri::Manager;

/// Holds `off`; missing means on.
const SETTING_FILE: &str = "release-video-memory-v1";
const RULE_FILE: &str = ".nv/nvidia-application-profiles-rc.d/unsloth-studio";
const RULE: &str = r#"# Written by Unsloth. Turn it off in Settings > Appearance > Rendering.
{
    "rules": [
        {
            "pattern": { "feature": "procname", "matches": "WebKitWebProcess" },
            "profile": [ "GLVidHeapReuseRatio", 0 ]
        }
    ]
}
"#;

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

fn read_setting(config_dir: &Path) -> bool {
    !fs::read_to_string(config_dir.join(SETTING_FILE)).is_ok_and(|text| text.trim() == "off")
}

fn write_setting(config_dir: &Path, release: bool) -> Result<()> {
    let path = config_dir.join(SETTING_FILE);
    if release {
        remove_if_present(&path)
    } else {
        crate::gpu_rendering::write_atomically(&path, b"off\n")
    }
}

fn sync_rule(home: &Path, wanted: bool) -> Result<()> {
    let path = home.join(RULE_FILE);
    if !wanted {
        return remove_if_present(&path);
    }
    if fs::read_to_string(&path).is_ok_and(|text| text == RULE) {
        return Ok(());
    }
    crate::gpu_rendering::write_atomically(&path, RULE.as_bytes())
}

fn sync_home_rule(wanted: bool) -> Result<()> {
    let home = dirs::home_dir().ok_or_else(|| Error::other("no home folder"))?;
    sync_rule(&home, wanted)
}

#[cfg(target_os = "linux")]
fn nvidia_driver_loaded() -> bool {
    crate::linux_webkit::nvidia_driver_version_line().is_some()
}

#[cfg(not(target_os = "linux"))]
fn nvidia_driver_loaded() -> bool {
    false
}

pub struct LaunchState {
    release: bool,
    available: bool,
}

/// Call before the web view starts: the driver reads the rule once per process.
pub fn apply_at_launch(config_dir: Option<&Path>) -> LaunchState {
    let release = config_dir.map_or(true, read_setting);
    // The rule is a file in the home folder, which belongs to an installed app.
    let portable = crate::portable::portable().is_some();
    let available = nvidia_driver_loaded() && !portable;
    if cfg!(target_os = "linux") && !portable {
        match sync_home_rule(release && available) {
            Ok(()) if available => info!("NVIDIA driver releases freed video memory: {release}"),
            Ok(()) => {}
            Err(error) => warn!("Could not update the NVIDIA rule ~/{RULE_FILE}: {error}"),
        }
    }
    LaunchState { release, available }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NvidiaVideoMemoryStatus {
    release: bool,
    /// Linux with the NVIDIA driver loaded.
    available: bool,
    restart_required: bool,
}

fn status(launch: &LaunchState, release: bool) -> NvidiaVideoMemoryStatus {
    NvidiaVideoMemoryStatus {
        release,
        available: launch.available,
        restart_required: release != launch.release,
    }
}

fn config_dir(app: &tauri::AppHandle) -> std::result::Result<PathBuf, String> {
    app.path()
        .desktop_config_dir()
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub fn get_nvidia_video_memory(
    app: tauri::AppHandle,
    launch: tauri::State<'_, LaunchState>,
) -> std::result::Result<NvidiaVideoMemoryStatus, String> {
    Ok(status(&launch, read_setting(&config_dir(&app)?)))
}

#[tauri::command]
pub fn set_nvidia_video_memory(
    app: tauri::AppHandle,
    launch: tauri::State<'_, LaunchState>,
    release: bool,
) -> std::result::Result<NvidiaVideoMemoryStatus, String> {
    if !launch.available {
        return Err("The NVIDIA driver is not loaded".to_string());
    }
    let dir = config_dir(&app)?;
    sync_home_rule(release)
        .and_then(|()| write_setting(&dir, release))
        .map_err(|error| error.to_string())?;
    Ok(status(&launch, release))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_on_until_turned_off() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_setting(dir.path()));
        write_setting(dir.path(), false).unwrap();
        assert!(!read_setting(dir.path()));
        write_setting(dir.path(), true).unwrap();
        write_setting(dir.path(), true).unwrap();
        assert!(read_setting(dir.path()));
    }

    #[test]
    fn the_rule_is_added_and_removed_beside_the_users_own() {
        let home = tempfile::tempdir().unwrap();
        let rule = home.path().join(RULE_FILE);
        let own = rule.with_file_name("mine");
        fs::create_dir_all(rule.parent().unwrap()).unwrap();
        fs::write(&own, "{}").unwrap();

        sync_rule(home.path(), true).unwrap();
        assert_eq!(fs::read_to_string(&rule).unwrap(), RULE);
        let written = fs::metadata(&rule).unwrap().modified().unwrap();
        sync_rule(home.path(), true).unwrap();
        assert_eq!(fs::metadata(&rule).unwrap().modified().unwrap(), written);

        sync_rule(home.path(), false).unwrap();
        sync_rule(home.path(), false).unwrap();
        assert!(!rule.exists() && own.exists());
    }

    #[test]
    fn the_rule_turns_the_pool_off_for_the_web_process_only() {
        let json: String = RULE.lines().filter(|line| !line.starts_with('#')).collect();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            parsed["rules"],
            serde_json::json!([{
                "pattern": { "feature": "procname", "matches": "WebKitWebProcess" },
                "profile": ["GLVidHeapReuseRatio", 0],
            }])
        );
    }

    #[test]
    fn a_change_waits_for_the_restart() {
        let launch = LaunchState {
            release: true,
            available: true,
        };
        assert!(!status(&launch, true).restart_required);
        let changed = serde_json::to_value(status(&launch, false)).unwrap();
        assert_eq!(changed["restartRequired"], true);
        assert_eq!(changed["available"], true);
    }
}
