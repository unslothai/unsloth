// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use std::ffi::OsString;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};

/// AppRun runs the unbundled binary copy with this to probe the host's WebKitGTK.
pub const PROBE_FLAG: &str = "--unsloth-webkit-probe";
/// The app runs itself with this to have GStreamer list its plugins ahead of their first use.
pub const PLUGIN_LIST_FLAG: &str = "--unsloth-gst-plugin-list";
/// Set by AppRun to a file whose name changes with the bundled GStreamer and the host's libraries.
#[cfg(target_os = "linux")]
const PLUGIN_LIST_ENV: &str = "GST_REGISTRY_1_0";
/// Set by AppRun to `host` or `bundled`.
pub const MODE_ENV: &str = "UNSLOTH_APPIMAGE_WEBKIT_MODE";
pub const REASON_ENV: &str = "UNSLOTH_APPIMAGE_WEBKIT_REASON";
static REASONS: [(&str, &str, bool); 10] = [
    ("auto", "", false),
    ("override", "UNSLOTH_APPIMAGE_WEBKIT=bundled is set", false),
    (
        "no-host-copy",
        "this AppImage has no host-WebKitGTK copy",
        false,
    ),
    (
        "no-timeout",
        "the host stack was not probed because `timeout` (coreutils) is missing; install it, \
         or start with UNSLOTH_APPIMAGE_WEBKIT=host",
        true,
    ),
    (
        "no-audio-sink",
        "the host GStreamer has no autoaudiosink; install GStreamer's good plugins \
         (gst-plugins-good, gstreamer1.0-plugins-good)",
        true,
    ),
    (
        "probe-failed",
        "the host GTK 3 / webkit2gtk-4.1 stack did not load; install webkit2gtk-4.1 2.54 or newer",
        true,
    ),
    (
        "probe-output",
        "the host probe gave an unrecognized answer; start with UNSLOTH_APPIMAGE_WEBKIT=host \
         to try the host stack",
        true,
    ),
    (
        "old-webkit",
        "the host WebKitGTK is older than 2.54; update webkit2gtk-4.1",
        true,
    ),
    (
        "invalid-override",
        "UNSLOTH_APPIMAGE_WEBKIT has an unknown value; use auto, host or bundled",
        true,
    ),
    ("unknown", "the launcher gave no reason", false),
];
const APPIMAGE: &str = "APPIMAGE";
/// libappindicator-sys's own order.
#[cfg(target_os = "linux")]
const APPINDICATOR_LIBRARIES: [&[u8]; 2] = [
    b"libayatana-appindicator3.so.1\0",
    b"libappindicator3.so.1\0",
];
/// No autoaudiosink: WebKitGTK aborts the page on its first media element.
#[cfg(target_os = "linux")]
const EXIT_NO_AUDIO_SINK: i32 = 4;
#[cfg(target_os = "linux")]
const AUDIO_SINK_PLUGIN: &str = "libgstautodetect.so";
/// GStreamer plugins and Debian packages that a generated H.264/AAC mp4 needs.
#[cfg(target_os = "linux")]
const MP4_PLAYBACK_PLUGINS: [(&str, &str); 2] = [
    ("libgstlibav.so", "gstreamer1.0-libav"),
    ("libgstisomp4.so", "gstreamer1.0-plugins-good"),
];

/// A host-mode AppImage loads system libraries, so treat it like a native install.
pub fn bundled_runtime(env: impl Fn(&str) -> Option<OsString>) -> bool {
    env(APPIMAGE).is_some() && env(MODE_ENV).as_deref() != Some("host".as_ref())
}

/// Never echoes the variable.
pub fn mode_label(env: impl Fn(&str) -> Option<OsString>) -> &'static str {
    if env(APPIMAGE).is_none() {
        "none"
    } else if bundled_runtime(env) {
        "bundled"
    } else {
        "host"
    }
}

fn reason(env: impl Fn(&str) -> Option<OsString>) -> &'static (&'static str, &'static str, bool) {
    let code = env(REASON_ENV);
    REASONS
        .iter()
        .find(|(name, _, _)| code.as_deref() == Some(name.as_ref()))
        .unwrap_or(&REASONS[REASONS.len() - 1])
}

/// Never echoes the variable.
pub fn reason_label(env: impl Fn(&str) -> Option<OsString>) -> &'static str {
    if env(APPIMAGE).is_none() {
        "none"
    } else {
        reason(env).0
    }
}

pub fn bundled_reason(env: impl Fn(&str) -> Option<OsString>) -> Option<(&'static str, bool)> {
    if !bundled_runtime(&env) {
        return None;
    }
    let (_, text, actionable) = reason(env);
    Some((text, *actionable))
}

/// The binary is BIND_NOW, so reaching the probe proves the stack loads; run before GTK or logging.
#[cfg(target_os = "linux")]
pub fn run_probe() -> Option<i32> {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() != Some(PROBE_FLAG.as_ref()) || args.next().is_some() {
        return None;
    }
    if !plugin_present(
        gstreamer_library_dir().as_deref(),
        |name| std::env::var_os(name),
        AUDIO_SINK_PLUGIN,
    ) {
        return Some(EXIT_NO_AUDIO_SINK);
    }
    let (major, minor, micro) = linked_webkit_version();
    println!("webkit={major}.{minor}.{micro}");
    Some(0)
}

/// Loading some 240 plugins takes 10 to 20 s, on the window's main thread if a page asks for media first.
#[cfg(target_os = "linux")]
pub fn run_plugin_list() -> Option<i32> {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() != Some(PLUGIN_LIST_FLAG.as_ref()) || args.next().is_some() {
        return None;
    }
    // SAFETY: NUL-terminated names; gst_init accepts null arguments, and nothing else runs yet.
    unsafe {
        // The bundle is unmounted once the app is gone.
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let library = libc::dlopen(
            b"libgstreamer-1.0.so.0\0".as_ptr().cast(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        );
        if library.is_null() {
            return Some(1);
        }
        let init = libc::dlsym(library, b"gst_init\0".as_ptr().cast());
        if init.is_null() {
            return Some(1);
        }
        let init: extern "C" fn(*mut libc::c_int, *mut *mut *mut libc::c_char) =
            std::mem::transmute(init);
        init(std::ptr::null_mut(), std::ptr::null_mut());
    }
    Some(0)
}

#[cfg(target_os = "linux")]
fn missing_plugin_list(env: impl Fn(&str) -> Option<OsString>) -> bool {
    bundled_runtime(&env)
        && env(PLUGIN_LIST_ENV).is_some_and(|list| !Path::new(&list).exists())
}

/// After an update of the app or of the host's libraries, make the new list in the background.
#[cfg(target_os = "linux")]
pub fn list_plugins_in_background() {
    if !missing_plugin_list(|name| std::env::var_os(name)) {
        return;
    }
    // The thread outlives its child, whose parent-death signal follows this thread.
    let _ = std::thread::Builder::new()
        .name("gst-plugin-list".to_string())
        .spawn(|| {
            // Reading the plugins would slow the start itself.
            std::thread::sleep(std::time::Duration::from_secs(5));
            let made = std::env::current_exe().and_then(|exe| {
                std::process::Command::new(exe)
                    .arg(PLUGIN_LIST_FLAG)
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
            });
            match made {
                Ok(status) if status.success() => log::info!("Listed the bundled GStreamer plugins"),
                other => log::warn!("Could not list the bundled GStreamer plugins: {other:?}"),
            }
        });
}

#[cfg(target_os = "linux")]
pub fn host_lacks_audio_sink() -> bool {
    let env = |name: &str| std::env::var_os(name);
    !bundled_runtime(env)
        && !plugin_present(gstreamer_library_dir().as_deref(), env, AUDIO_SINK_PLUGIN)
}

#[cfg(target_os = "linux")]
fn missing_mp4_playback_packages(
    bundled: bool,
    library_dir: Option<&Path>,
    env: impl Fn(&str) -> Option<OsString>,
) -> Vec<&'static str> {
    if bundled {
        return Vec::new();
    }
    MP4_PLAYBACK_PLUGINS
        .iter()
        .filter(|(plugin, _)| !plugin_present(library_dir, &env, plugin))
        .map(|(_, package)| *package)
        .collect()
}

/// For the Video page; always empty off Linux.
#[tauri::command]
pub fn missing_media_codec_packages() -> Vec<&'static str> {
    #[cfg(target_os = "linux")]
    {
        let env = |name: &str| std::env::var_os(name);
        // The notice is an apt command: say nothing on rpm / pacman systems.
        if !Path::new("/etc/debian_version").is_file() {
            return Vec::new();
        }
        missing_mp4_playback_packages(
            bundled_runtime(env),
            gstreamer_library_dir().as_deref(),
            env,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

/// Mirrors GStreamer's search; reads disk because building the registry can outlast the probe timeout.
#[cfg(target_os = "linux")]
fn plugin_present(
    library_dir: Option<&Path>,
    env: impl Fn(&str) -> Option<OsString>,
    plugin: &str,
) -> bool {
    let var = |name: &str| env(&format!("{name}_1_0")).or_else(|| env(name));
    let mut directories: Vec<PathBuf> = var("GST_PLUGIN_PATH")
        .map(|paths| std::env::split_paths(&paths).collect())
        .unwrap_or_default();
    match var("GST_PLUGIN_SYSTEM_PATH") {
        Some(paths) => directories.extend(std::env::split_paths(&paths)),
        None => match library_dir {
            Some(library_dir) => directories.push(library_dir.join("gstreamer-1.0")),
            None => return true,
        },
    }
    directories
        .iter()
        .any(|directory| directory.is_absolute() && directory.join(plugin).is_file())
}

#[cfg(target_os = "linux")]
fn gstreamer_library_dir() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: NUL-terminated names; the file name is copied before the handle closes.
    let library = unsafe {
        let handle = libc::dlopen(
            b"libgstreamer-1.0.so.0\0".as_ptr().cast(),
            libc::RTLD_LAZY | libc::RTLD_LOCAL,
        );
        if handle.is_null() {
            return None;
        }
        let symbol = libc::dlsym(handle, b"gst_init\0".as_ptr().cast());
        let mut info: libc::Dl_info = std::mem::zeroed();
        let library = (!symbol.is_null()
            && libc::dladdr(symbol, &mut info) != 0
            && !info.dli_fname.is_null())
        .then(|| {
            let name = std::ffi::CStr::from_ptr(info.dli_fname).to_bytes();
            PathBuf::from(std::ffi::OsStr::from_bytes(name))
        });
        libc::dlclose(handle);
        library
    }?;
    Some(library.canonicalize().ok()?.parent()?.to_path_buf())
}

/// libappindicator-sys panics if neither appindicator library loads; the tray must never pick AppRun's WebKitGTK.
#[cfg(target_os = "linux")]
pub fn tray_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        APPINDICATOR_LIBRARIES
            .iter()
            .any(|name| library_loads(name))
    })
}

#[cfg(not(target_os = "linux"))]
pub fn tray_available() -> bool {
    true
}

#[cfg(target_os = "linux")]
fn library_loads(name: &[u8]) -> bool {
    // SAFETY: a NUL-terminated name; the handle is closed straight away.
    unsafe {
        let handle = libc::dlopen(name.as_ptr().cast(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if handle.is_null() {
            return false;
        }
        libc::dlclose(handle);
        true
    }
}

#[cfg(target_os = "linux")]
pub fn linked_webkit_version() -> (u32, u32, u32) {
    // SAFETY: plain getters with no preconditions; no GTK initialization needed.
    unsafe {
        (
            webkit2gtk_sys::webkit_get_major_version(),
            webkit2gtk_sys::webkit_get_minor_version(),
            webkit2gtk_sys::webkit_get_micro_version(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| OsString::from(value))
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn only_a_bundled_launch_without_a_list_makes_one() {
        let folder = std::env::temp_dir().join(format!("unsloth-gst-list-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let list = folder.join("gstreamer-1.bin");
        let path = list.to_str().unwrap();
        let bundled = [(APPIMAGE, "/tmp/Unsloth.AppImage"), (PLUGIN_LIST_ENV, path)];
        assert!(missing_plugin_list(env(&bundled)));
        assert!(!missing_plugin_list(env(&bundled[..1])), "AppRun set no list");
        assert!(!missing_plugin_list(env(&bundled[1..])), "not an AppImage");
        assert!(!missing_plugin_list(env(&[bundled[0], bundled[1], (MODE_ENV, "host")])));
        std::fs::write(&list, b"x").unwrap();
        assert!(!missing_plugin_list(env(&bundled)));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn only_an_exact_host_mode_leaves_the_bundled_runtime() {
        assert!(!bundled_runtime(env(&[])));
        assert!(!bundled_runtime(env(&[(MODE_ENV, "host")])));
        for mode in [
            None,
            Some("bundled"),
            Some("HOST"),
            Some("host "),
            Some(""),
            Some("x"),
        ] {
            let mut vars = vec![(APPIMAGE, "/tmp/Unsloth.AppImage")];
            if let Some(mode) = mode {
                vars.push((MODE_ENV, mode));
            }
            assert!(bundled_runtime(env(&vars)), "{mode:?}");
        }
        assert!(!bundled_runtime(env(&[
            (APPIMAGE, "/tmp/Unsloth.AppImage"),
            (MODE_ENV, "host")
        ])));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_audio_sink_plugin_is_looked_up_where_gstreamer_scans() {
        let host = tempfile::tempdir().unwrap();
        let library_dir = host.path().join("lib");
        let default = library_dir.join("gstreamer-1.0");
        let extra = host.path().join("extra");
        for directory in [&default, &extra] {
            std::fs::create_dir_all(directory).unwrap();
        }
        let extra_path = format!("/nonexistent:{}", extra.display());
        let present = |vars: &[(&str, &str)]| {
            plugin_present(Some(&library_dir), env(vars), AUDIO_SINK_PLUGIN)
        };

        assert!(plugin_present(None, env(&[]), AUDIO_SINK_PLUGIN));
        assert!(!present(&[]));
        std::fs::write(extra.join(AUDIO_SINK_PLUGIN), b"").unwrap();
        assert!(!present(&[]));
        for name in [
            "GST_PLUGIN_PATH",
            "GST_PLUGIN_PATH_1_0",
            "GST_PLUGIN_SYSTEM_PATH",
            "GST_PLUGIN_SYSTEM_PATH_1_0",
        ] {
            assert!(present(&[(name, &extra_path)]), "{name}");
        }
        assert!(!present(&[
            ("GST_PLUGIN_PATH_1_0", ""),
            ("GST_PLUGIN_PATH", &extra_path)
        ]));

        std::fs::remove_file(extra.join(AUDIO_SINK_PLUGIN)).unwrap();
        std::fs::write(default.join(AUDIO_SINK_PLUGIN), b"").unwrap();
        assert!(present(&[]));
        assert!(present(&[("GST_PLUGIN_PATH", &extra_path)]));
        assert!(!present(&[("GST_PLUGIN_SYSTEM_PATH", &extra_path)]));
        assert!(!present(&[
            ("GST_PLUGIN_SYSTEM_PATH_1_0", ""),
            ("GST_PLUGIN_SYSTEM_PATH", "")
        ]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn missing_mp4_playback_plugins_name_their_debian_packages() {
        let host = tempfile::tempdir().unwrap();
        let library_dir = host.path().join("lib");
        let plugins = library_dir.join("gstreamer-1.0");
        std::fs::create_dir_all(&plugins).unwrap();
        let missing =
            |bundled| missing_mp4_playback_packages(bundled, Some(&library_dir), env(&[]));

        std::fs::write(plugins.join("libgstvideoparsersbad.so"), b"").unwrap();
        assert_eq!(
            missing(false),
            vec!["gstreamer1.0-libav", "gstreamer1.0-plugins-good"]
        );
        assert!(missing(true).is_empty(), "a bundled AppImage ships its own");
        std::fs::write(plugins.join("libgstisomp4.so"), b"").unwrap();
        assert_eq!(missing(false), vec!["gstreamer1.0-libav"]);
        std::fs::write(plugins.join("libgstlibav.so"), b"").unwrap();
        assert!(missing(false).is_empty());
        assert!(missing_mp4_playback_packages(false, None, env(&[])).is_empty());
    }

    #[test]
    fn the_deb_recommends_the_mp4_playback_packages() {
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let recommends = &conf["bundle"]["linux"]["deb"]["recommends"];
        for package in [
            "gstreamer1.0-plugins-bad",
            "gstreamer1.0-plugins-good",
            "gstreamer1.0-libav",
        ] {
            assert!(
                recommends.as_array().unwrap().iter().any(|p| p == package),
                "{package} missing from {recommends}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_gstreamer_webkit_loaded_is_found_on_disk() {
        let library_dir = gstreamer_library_dir().expect("WebKitGTK links GStreamer");
        assert!(library_dir.join("libgstreamer-1.0.so.0").exists());
    }

    #[test]
    fn every_launcher_reason_code_has_a_label_and_a_bundled_explanation() {
        let apprun = include_str!("../linux/appimage-apprun.sh");
        let codes: Vec<&str> = apprun
            .lines()
            .filter_map(|line| line.trim().strip_prefix("unsloth_webkit_reason="))
            .collect();
        assert!(codes.len() >= 10, "{codes:?}");
        for code in codes {
            let vars = [(APPIMAGE, "/a"), (MODE_ENV, "bundled"), (REASON_ENV, code)];
            assert_eq!(reason_label(env(&vars)), code);
            let (text, _) = bundled_reason(env(&vars)).unwrap();
            assert!(code == "auto" || !text.is_empty(), "{code}");
        }
    }

    #[test]
    fn the_reason_label_never_echoes_the_variable() {
        assert_eq!(reason_label(env(&[(REASON_ENV, "override")])), "none");
        for value in ["", "<script>", "no-audio-sink\nx", "NO-AUDIO-SINK"] {
            assert_eq!(
                reason_label(env(&[(APPIMAGE, "/a"), (REASON_ENV, value)])),
                "unknown",
                "{value:?}"
            );
        }
        assert_eq!(reason_label(env(&[(APPIMAGE, "/a")])), "unknown");
    }

    #[test]
    fn only_a_bundled_appimage_explains_its_runtime() {
        assert_eq!(bundled_reason(env(&[(REASON_ENV, "no-audio-sink")])), None);
        assert_eq!(
            bundled_reason(env(&[
                (APPIMAGE, "/a"),
                (MODE_ENV, "host"),
                (REASON_ENV, "auto")
            ])),
            None
        );
        let bundled = |code| {
            bundled_reason(env(&[
                (APPIMAGE, "/a"),
                (MODE_ENV, "bundled"),
                (REASON_ENV, code),
            ]))
            .unwrap()
        };
        let (text, actionable) = bundled("no-audio-sink");
        assert!(actionable && text.contains("gst-plugins-good"), "{text}");
        assert!(!bundled("override").1);
        assert!(!bundled("no-host-copy").1);
        assert!(!bundled("garbage").1);
    }

    #[test]
    fn the_diagnostics_label_is_one_of_three_values() {
        assert_eq!(mode_label(env(&[])), "none");
        assert_eq!(
            mode_label(env(&[(APPIMAGE, "/a"), (MODE_ENV, "host")])),
            "host"
        );
        for mode in ["bundled", "<script>", "host\nx"] {
            assert_eq!(
                mode_label(env(&[(APPIMAGE, "/a"), (MODE_ENV, mode)])),
                "bundled"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_linked_webkit_reports_a_plausible_version() {
        let (major, minor, _) = linked_webkit_version();
        assert_eq!(major, 2);
        assert!(minor >= 36, "{minor}");
    }
}
