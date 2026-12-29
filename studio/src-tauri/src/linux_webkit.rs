// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

use std::ffi::{CString, OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::Path;

use crate::gpu_rendering::GpuRendering;

const APPIMAGE: &str = "APPIMAGE";
const GLES_V2: &[u8] = b"libGLESv2.so.2\0";

const WAYLAND_DISPLAY: &str = "WAYLAND_DISPLAY";
const X11_DISPLAY: &str = "DISPLAY";
const WAYLAND_SOCKET: &str = "WAYLAND_SOCKET";
const X11_SOCKET_DIR: &str = "/tmp/.X11-unix";
const DEFAULT_WAYLAND_SOCKET: &str = "wayland-0";
const GDK_BACKEND: &str = "GDK_BACKEND";
const FORCE_SHARED_MEMORY: &str = "WEBKIT_DMABUF_RENDERER_FORCE_SHM";
const DISABLE_DMABUF: &str = "WEBKIT_DISABLE_DMABUF_RENDERER";
// disable-nvidia-dmabuf.patch's opt-out; WebKit returns on DISABLE_DMABUF first, so we must honour it.
const FORCE_DMABUF: &str = "WEBKIT_FORCE_DMABUF_RENDERER";
// Turns accelerated compositing off outright; compositing_disabled_by says which values do.
const DISABLE_COMPOSITING: &str = "WEBKIT_DISABLE_COMPOSITING_MODE";
// Skia rasterizes on the CPU even with GPU compositing on.
const SKIA_CPU_RENDERING: &str = "WEBKIT_SKIA_ENABLE_CPU_RENDERING";
// From 2.46, Skia paints on the GPU whenever compositing is on.
const SKIA_MIN_VERSION: (u32, u32) = (2, 46);
// Below this the GPU look also needs hardware_gl_available.
const GPU_PAINTING_ASSUMED_FROM: (u32, u32) = (2, 54);
const DEV_DIR: &str = "/dev";
const DRM_CLASS_DIR: &str = "/sys/class/drm";
// glvnd's default vendor search path.
const EGL_VENDOR_DIRS: [&str; 2] = ["/etc/glvnd/egl_vendor.d", "/usr/share/glvnd/egl_vendor.d"];
// Virtual GPU drivers are omitted: without host 3D, Mesa falls back to llvmpipe on their render node.
const MESA_GPU_DRIVERS: &[&str] = &[
    "amdgpu", "asahi", "etnaviv", "i915", "lima", "msm", "nouveau", "panfrost", "panthor",
    "radeon", "v3d", "xe",
];
// Each can put WebKit on llvmpipe on a host with a GPU, so they void the evidence.
const GL_SELECTION_OVERRIDES: &[&str] = &[
    "LIBGL_ALWAYS_SOFTWARE",
    "GALLIUM_DRIVER",
    "MESA_LOADER_DRIVER_OVERRIDE",
    "__EGL_VENDOR_LIBRARY_FILENAMES",
    "__EGL_VENDOR_LIBRARY_DIRS",
];
// With the AppImage's GStreamer, the GL video sink cannot make a context on NVIDIA: frames stay black.
const GST_DISABLE_GL_SINK: &str = "WEBKIT_GST_DISABLE_GL_SINK";
// Our variable, not WebKit's.
const DISABLE_COMPOSITING_SETTING: &str = "UNSLOTH_WEBKIT_DISABLE_COMPOSITING";
// Lists variables we set, so a relaunch (env is kept) can tell ours from an operator's.
const APPLIED_WORKAROUND: &str = "UNSLOTH_WEBKIT_RENDERER_WORKAROUND";
const FORCE_SHARED_MEMORY_MIN_VERSION: (u32, u32) = (2, 44);
// WebKit reads only the value "1".
const DISABLE_MEMORY_PRESSURE_MONITOR: &str = "WEBKIT_DISABLE_MEMORY_PRESSURE_MONITOR";
// Marks DISABLE_MEMORY_PRESSURE_MONITOR as ours.
const APPLIED_MEMORY_PRESSURE_WORKAROUND: &str = "UNSLOTH_WEBKIT_MEMORY_PRESSURE_WORKAROUND";
// 2.54.0's microtask call cache outlives code deleted under memory pressure; fixed in 2.55.1.
const STALE_MICROTASK_CACHE_VERSIONS: std::ops::Range<(u32, u32, u32)> = (2, 54, 0)..(2, 55, 1);
// Both proprietary and open nvidia modules publish this; nouveau does not.
const NVIDIA_DRIVER_VERSION_PATH: &str = "/proc/driver/nvidia/version";
// Composited WebKit leaks a sync_file per frame on 580 drivers (#10214, #10795); older/unreadable stay off.
const NVIDIA_COMPOSITING_MIN_BRANCH: u32 = 590;

const NVIDIA_REASON: &str = "NVIDIA driver loaded (no Wayland session)";
const NVIDIA_APPIMAGE_X11_REASON: &str = "NVIDIA driver loaded (AppImage on X11)";
const NVIDIA_WAYLAND_REASON: &str = "NVIDIA driver loaded (Wayland session)";
const NVIDIA_WAYLAND_SHM_REASON: &str =
    "NVIDIA driver loaded (Wayland session, bundled WebKitGTK before 2.54.2)";
const NVIDIA_WAYLAND_OPERATOR_COMPOSITING_REASON: &str =
    "NVIDIA driver loaded (Wayland session, compositing turned off by the environment)";
const NVIDIA_APPIMAGE_GLES_REASON: &str =
    "NVIDIA driver loaded; AppImage without a usable GLES library";
const WAYLAND_REASON: &str = "Wayland session";
const APPIMAGE_GLES_REASON: &str = "AppImage without a usable GLES library";
const COMPOSITING_FORCED_REASON: &str = "compositing workaround requested by the environment";
const GPU_OFF_REASON: &str = "GPU rendering off (setting)";
const INTEL_XE_REASON: &str = "single discrete Intel xe GPU (avoid competing with inference)";
const GPU_ON_REASON: &str = "GPU rendering on (setting)";
const GPU_ON_OLD_NVIDIA_REASON: &str =
    "GPU rendering on (setting), held off: NVIDIA drivers before 590 leak with compositing on X11";
const GPU_UNSAFE_REASON: &str = "GPU rendering crashed at launch on this host before";
const NVIDIA_WAYLAND_GPU_REASON: &str = "NVIDIA driver loaded (Wayland session, WebKitGTK 2.54.2+)";
const AMD_WAYLAND_GPU_REASON: &str = "AMD GPU (Wayland session, WebKitGTK 2.54.2+)";
const FORCE_DMABUF_REASON: &str = "DMA-BUF renderer requested by the environment (Wayland session)";
// 2.54.0/1 hit Error 71 under explicit sync (bug 280210); 2.54.2 has the fix (324551). Others may still crash.
const WAYLAND_GPU_MIN_VERSION: (u32, u32, u32) = (2, 54, 2);
// Compositing off leaves NVIDIA X11 windows blank or flickering on 2.54+ (#16318).
const NVIDIA_X11_BLANK_WITHOUT_COMPOSITING: (u32, u32, u32) = (2, 54, 0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SingleGpu {
    Amd,
    IntelXe,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuInputs {
    pub setting: GpuRendering,
    pub unsafe_flag: bool,
    single_gpu: Option<SingleGpu>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderingWorkaround {
    ForceSharedMemory,
    /// NVIDIA only: FORCE_DMABUF stands down the patched isNVIDIA() check so FORCE_SHM is reached.
    ForceSharedMemoryOnNvidia,
    /// Also sets the non-GL video sink the bundled GStreamer needs.
    ForceSharedMemoryOnNvidiaAppImage,
    DisableCompositingOnNvidiaX11,
    /// CPU path on X11 off NVIDIA: SHM keeps a transport, unlike DISABLE_DMABUF.
    DisableCompositingOnX11,
    /// Added to the Wayland transport: WebKitGTK 2.53+ non-composited mode still uses DMA-BUF (#13875).
    DisableCompositingOnNvidiaWayland,
    DisableDmabuf,
    DisableCompositing,
}

impl RenderingWorkaround {
    fn variables(self) -> &'static [&'static str] {
        match self {
            Self::ForceSharedMemory => &[FORCE_SHARED_MEMORY],
            Self::ForceSharedMemoryOnNvidia => &[FORCE_SHARED_MEMORY, FORCE_DMABUF],
            Self::ForceSharedMemoryOnNvidiaAppImage => {
                &[FORCE_SHARED_MEMORY, FORCE_DMABUF, GST_DISABLE_GL_SINK]
            }
            Self::DisableCompositingOnNvidiaX11 => {
                &[FORCE_SHARED_MEMORY, FORCE_DMABUF, DISABLE_COMPOSITING]
            }
            Self::DisableCompositingOnX11 => &[FORCE_SHARED_MEMORY, DISABLE_COMPOSITING],
            Self::DisableCompositingOnNvidiaWayland => &[DISABLE_DMABUF, DISABLE_COMPOSITING],
            Self::DisableDmabuf => &[DISABLE_DMABUF],
            Self::DisableCompositing => &[DISABLE_COMPOSITING],
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RenderingPlan {
    Apply(RenderingWorkaround, &'static str),
    PreserveEnvironment,
    /// Keep WebKit's GPU path. `force_dmabuf` also stands down disable-nvidia-dmabuf.patch.
    Gpu {
        force_dmabuf: bool,
        reason: &'static str,
    },
}

fn claimed_by_this_app(env: &impl Fn(&str) -> Option<OsString>, variable: &str) -> bool {
    env(APPLIED_WORKAROUND)
        .unwrap_or_default()
        .to_string_lossy()
        .split(',')
        .any(|claimed| claimed == variable)
}

fn env_override(env: &impl Fn(&str) -> Option<OsString>) -> Option<&'static str> {
    let operator = |variable: &str| env(variable).is_some() && !claimed_by_this_app(env, variable);
    for variable in [DISABLE_DMABUF, FORCE_SHARED_MEMORY, DISABLE_COMPOSITING] {
        if operator(variable) {
            return Some(variable);
        }
    }
    if env(DISABLE_COMPOSITING_SETTING)
        .as_deref()
        .and_then(compositing_setting)
        .is_some()
    {
        return Some(DISABLE_COMPOSITING_SETTING);
    }
    if operator(FORCE_DMABUF)
        && env(FORCE_DMABUF)
            .as_deref()
            .is_some_and(force_dmabuf_requested)
    {
        return Some(FORCE_DMABUF);
    }
    None
}

fn session_is_wayland(
    env: &impl Fn(&str) -> Option<OsString>,
    wayland_socket: bool,
    x11_open: bool,
) -> bool {
    // Decide by which backend opens: WAYLAND_DISPLAY and DISPLAY can outlive their servers.
    selected_backend_is_wayland(
        env(GDK_BACKEND).as_deref().unwrap_or(OsStr::new("*")),
        wayland_socket,
        x11_open,
    )
}

/// Mirrors gdk_display_manager_open_display: entries in order, first that opens wins, '*' is wayland, x11.
fn selected_backend_is_wayland(backends: &OsStr, wayland_open: bool, x11_display: bool) -> bool {
    let mut named_wayland = false;
    for backend in backends.to_string_lossy().split(',') {
        match backend {
            "wayland" if wayland_open => return true,
            "wayland" => named_wayland = true,
            "x11" if x11_display => return false,
            "*" if wayland_open => return true,
            "*" if x11_display => return false,
            _ => continue,
        }
    }
    // Keep Wayland when nothing else opened, so an unseen socket is not read as X11.
    named_wayland
}

fn supports_force_shared_memory((major, minor, _micro): (u32, u32, u32)) -> bool {
    (major, minor) >= FORCE_SHARED_MEMORY_MIN_VERSION
}

/// WebKit checks only the first byte against '0', so an empty value is a request.
fn force_dmabuf_requested(value: &OsStr) -> bool {
    value.as_encoded_bytes().first() != Some(&b'0')
}

fn operator_forces_dmabuf(env: &impl Fn(&str) -> Option<OsString>) -> bool {
    !claimed_by_this_app(env, FORCE_DMABUF)
        && env(FORCE_DMABUF)
            .as_deref()
            .is_some_and(force_dmabuf_requested)
}

/// Composited shared memory instead of the GPU path: with GTK 3 only WebKit's EGLImage buffers give the explicit sync surface.
fn nvidia_wayland_shared_memory(
    env: &impl Fn(&str) -> Option<OsString>,
    webkit_version: (u32, u32, u32),
    gles_usable: bool,
    nvidia_driver_branch: Option<u32>,
    wayland_session: bool,
) -> bool {
    wayland_session
        && gles_usable
        && crate::appimage_webkit::bundled_runtime(env)
        && !operator_forces_dmabuf(env)
        && supports_force_shared_memory(webkit_version)
        && webkit_version < WAYLAND_GPU_MIN_VERSION
        && nvidia_driver_branch.is_some_and(|branch| branch >= NVIDIA_COMPOSITING_MIN_BRANCH)
}

/// As HardwareAccelerationManager.cpp: any non-empty value except exactly "0" turns compositing off.
fn compositing_disabled_by(value: &OsStr) -> bool {
    let value = value.as_encoded_bytes();
    !value.is_empty() && value != b"0"
}

/// True when unsure: the frontend then flattens large blurred shadows, which costs little on a GPU.
fn paints_on_cpu(
    env: impl Fn(&str) -> Option<OsString>,
    webkit_version: (u32, u32, u32),
    gpu: GpuInputs,
    hardware_gl: impl FnOnce() -> bool,
) -> bool {
    let version = (webkit_version.0, webkit_version.1);
    if gpu.unsafe_flag || gpu.setting == GpuRendering::Off || version < SKIA_MIN_VERSION {
        return true;
    }
    // No NVIDIA case: distro patches only force SHM, Skia stays on GPU. An empty DISABLE_DMABUF still counts.
    let set_unless_zero =
        |name: &str| env(name).is_some_and(|value| value.as_encoded_bytes() != b"0");
    set_unless_zero(DISABLE_DMABUF)
        || set_unless_zero(SKIA_CPU_RENDERING)
        || env(DISABLE_COMPOSITING)
            .as_deref()
            .is_some_and(compositing_disabled_by)
        || (version < GPU_PAINTING_ASSUMED_FROM && !hardware_gl())
}

/// Reads only files and permissions: opening a device or NVIDIA's per-GPU procfs can wake the GPU.
fn hardware_gl_available(
    env: impl Fn(&str) -> Option<OsString>,
    dev_dir: &Path,
    drm_class_dir: &Path,
    egl_vendor_dirs: &[&Path],
) -> bool {
    if GL_SELECTION_OVERRIDES
        .iter()
        .any(|name| env(name).is_some())
    {
        return false;
    }
    let vendors = egl_vendor_libraries(egl_vendor_dirs);
    let installed = |prefix: &str| vendors.iter().any(|library| library.starts_with(prefix));
    (installed("libEGL_nvidia") && nvidia_devices_accessible(dev_dir))
        || (installed("libEGL_mesa") && mesa_render_node_accessible(dev_dir, drm_class_dir))
}

fn nvidia_devices_accessible(dev_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dev_dir) else {
        return false;
    };
    node_accessible(&dev_dir.join("nvidiactl"))
        && entries.flatten().any(|entry| {
            let name = entry.file_name();
            let gpu = name
                .as_bytes()
                .strip_prefix(b"nvidia")
                .is_some_and(|minor| !minor.is_empty() && minor.iter().all(u8::is_ascii_digit));
            gpu && node_accessible(&entry.path())
        })
}

fn mesa_render_node_accessible(dev_dir: &Path, drm_class_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(drm_class_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let driver = std::fs::read_link(entry.path().join("device/driver")).ok();
        name.as_bytes().starts_with(b"renderD")
            && driver
                .as_deref()
                .and_then(Path::file_name)
                .and_then(OsStr::to_str)
                .is_some_and(|driver| MESA_GPU_DRIVERS.contains(&driver))
            && node_accessible(&dev_dir.join("dri").join(&name))
    })
}

/// One GPU only: mixed hosts hit Error 71 (#13875), and KWin 6.8.0/1 wakes an idle second GPU on each GPU-drawn frame (KDE bug 527244).
fn single_gpu_host(
    env: impl Fn(&str) -> Option<OsString>,
    dev_dir: &Path,
    drm_class_dir: &Path,
    egl_vendor_dirs: &[&Path],
) -> Option<SingleGpu> {
    let mut device = None;
    for entry in std::fs::read_dir(drm_class_dir).ok()? {
        let entry = entry.ok()?;
        if entry.file_name().as_bytes().starts_with(b"renderD") {
            if device.is_some() {
                return None;
            }
            device = Some(entry.path().join("device"));
        }
    }
    let device = device?;
    let driver = std::fs::read_link(device.join("driver")).ok()?;
    match driver.file_name()?.to_str()? {
        "amdgpu" if hardware_gl_available(env, dev_dir, drm_class_dir, egl_vendor_dirs) => {
            Some(SingleGpu::Amd)
        }
        "xe" => {
            // Integrated xe is at 00:02.0; the Arc card in #17722 sits behind a PCIe bridge.
            let pci = std::fs::read_link(device).ok()?;
            let slot = pci.file_name()?.to_str()?;
            slot.ends_with(":00.0").then_some(SingleGpu::IntelXe)
        }
        _ => None,
    }
}

fn egl_vendor_libraries(dirs: &[&Path]) -> Vec<String> {
    dirs.iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .flatten()
        .filter(|entry| entry.path().extension() == Some(OsStr::new("json")))
        .filter_map(|entry| std::fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .filter_map(|vendor| {
            let path = Path::new(vendor["ICD"]["library_path"].as_str()?);
            Some(path.file_name()?.to_str()?.to_owned())
        })
        .collect()
}

/// access(2), not open(2): opening a GPU device can wake it.
fn node_accessible(path: &Path) -> bool {
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(path.as_ptr(), libc::R_OK | libc::W_OK) == 0 }
}

/// TextureMapper (before 2.54) blurs later layers into a backdrop-filter; see `webkit-legacy-compositor`.
pub fn legacy_compositor(webkit_version: (u32, u32, u32)) -> bool {
    webkit_version < (2, 54, 0)
}

/// Lenient so that someone who wrote `false` is not stranded on the fallback they opted out of.
fn compositing_setting(value: &OsStr) -> Option<bool> {
    match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn rendering_plan(
    env: impl Fn(&str) -> Option<OsString>,
    webkit_version: (u32, u32, u32),
    gles_usable: bool,
    nvidia_driver_branch: Option<u32>,
    wayland_socket: bool,
    x11_open: bool,
    gpu: GpuInputs,
) -> RenderingPlan {
    let nvidia_driver_loaded = nvidia_driver_branch.is_some();
    // Either variable below, even `=0` or empty, is an operator override unless our marker claims it.
    let ours = |variable: &str| claimed_by_this_app(&env, variable);

    if env(DISABLE_DMABUF).is_some() && !ours(DISABLE_DMABUF) {
        return RenderingPlan::PreserveEnvironment;
    }
    if env(FORCE_SHARED_MEMORY).is_some() && !ours(FORCE_SHARED_MEMORY) {
        return RenderingPlan::PreserveEnvironment;
    }
    // `=0` or empty leaves compositing on, so preserve the operator's environment.
    let operator_compositing = env(DISABLE_COMPOSITING).filter(|_| !ours(DISABLE_COMPOSITING));
    if operator_compositing
        .as_deref()
        .is_some_and(|value| !compositing_disabled_by(value))
    {
        return RenderingPlan::PreserveEnvironment;
    }
    let operator_compositing_off = operator_compositing.is_some();

    // Operator's DMA-BUF request: only missing GLES or an earlier launch crash outranks it.
    let force_dmabuf = operator_forces_dmabuf(&env);

    let is_appimage = crate::appimage_webkit::bundled_runtime(&env);
    let wayland_session = session_is_wayland(&env, wayland_socket, x11_open);
    let nvidia_x11 = nvidia_driver_loaded
        && !force_dmabuf
        && !wayland_session
        && gles_usable
        && supports_force_shared_memory(webkit_version);

    // Compositing off alone still commits DMA-BUF on 2.53+, causing Error 71 on NVIDIA Wayland (#12845).
    if operator_compositing_off {
        if nvidia_driver_loaded && !force_dmabuf && wayland_session {
            return RenderingPlan::Apply(
                RenderingWorkaround::DisableDmabuf,
                NVIDIA_WAYLAND_OPERATOR_COMPOSITING_REASON,
            );
        }
        return RenderingPlan::PreserveEnvironment;
    }

    // Compositing off is opt-in: on NVIDIA Wayland mixed-GPU open-module hosts it can hit Error 71 (#9734, #13875).
    let setting = env(DISABLE_COMPOSITING_SETTING);
    let requested = |wanted: bool| setting.as_deref().and_then(compositing_setting) == Some(wanted);
    let nvidia_x11_compositing_off = || {
        if webkit_version >= NVIDIA_X11_BLANK_WITHOUT_COMPOSITING {
            RenderingWorkaround::DisableDmabuf
        } else {
            RenderingWorkaround::DisableCompositingOnNvidiaX11
        }
    };
    if requested(true) {
        let workaround = if nvidia_x11 {
            nvidia_x11_compositing_off()
        } else if nvidia_driver_loaded && !force_dmabuf && wayland_session {
            RenderingWorkaround::DisableCompositingOnNvidiaWayland
        } else {
            RenderingWorkaround::DisableCompositing
        };
        return RenderingPlan::Apply(workaround, COMPOSITING_FORCED_REASON);
    }

    // libepoxy loads GLES at runtime; without it no setting can keep DMA-BUF.
    let missing_appimage_gles = is_appimage && !gles_usable;
    // Composited SHM on NVIDIA; an AppImage also needs the non-GL video sink, unless the operator chose one.
    let nvidia_shared_memory = || {
        let operator_sink = env(GST_DISABLE_GL_SINK).is_some() && !ours(GST_DISABLE_GL_SINK);
        if is_appimage && !operator_sink {
            RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage
        } else {
            RenderingWorkaround::ForceSharedMemoryOnNvidia
        }
    };
    // Forced DMA-BUF yields only to missing GLES. On Wayland it can crash (WebKit bug 280210), so supervise it.
    if force_dmabuf {
        if missing_appimage_gles {
            return RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, APPIMAGE_GLES_REASON);
        }
        if !wayland_session {
            return RenderingPlan::PreserveEnvironment;
        }
        if gpu.unsafe_flag {
            return RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON);
        }
        return RenderingPlan::Gpu {
            force_dmabuf: false,
            reason: FORCE_DMABUF_REASON,
        };
    }

    // The GPU rendering setting, only while no operator variable has decided already.
    if setting.as_deref().and_then(compositing_setting).is_none() {
        if missing_appimage_gles && gpu.setting != GpuRendering::Auto {
            let reason = if nvidia_driver_loaded {
                NVIDIA_APPIMAGE_GLES_REASON
            } else {
                APPIMAGE_GLES_REASON
            };
            return RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, reason);
        }
        let shared_memory = gles_usable && supports_force_shared_memory(webkit_version);
        let cpu_path = |reason| {
            // X11 keeps an SHM transport with compositing off; DISABLE_DMABUF can leave none.
            let workaround = if wayland_session || !shared_memory {
                RenderingWorkaround::DisableDmabuf
            } else if nvidia_driver_loaded {
                nvidia_x11_compositing_off()
            } else {
                RenderingWorkaround::DisableCompositingOnX11
            };
            RenderingPlan::Apply(workaround, reason)
        };
        match gpu.setting {
            GpuRendering::Off => return cpu_path(GPU_OFF_REASON),
            GpuRendering::Auto
                if !nvidia_driver_loaded && gpu.single_gpu == Some(SingleGpu::IntelXe) =>
            {
                return cpu_path(INTEL_XE_REASON);
            }
            GpuRendering::Auto | GpuRendering::On
                if nvidia_wayland_shared_memory(
                    &env,
                    webkit_version,
                    gles_usable,
                    nvidia_driver_branch,
                    wayland_session,
                ) =>
            {
                return if gpu.unsafe_flag {
                    RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON)
                } else {
                    RenderingPlan::Apply(nvidia_shared_memory(), NVIDIA_WAYLAND_SHM_REASON)
                };
            }
            GpuRendering::On if gpu.unsafe_flag && wayland_session => {
                return RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON);
            }
            // Old NVIDIA X11 drivers leak until the window stalls, too late for fallback, so On keeps compositing off.
            GpuRendering::On if nvidia_driver_loaded && !wayland_session && shared_memory => {
                if nvidia_driver_branch
                    .is_some_and(|branch| branch >= NVIDIA_COMPOSITING_MIN_BRANCH)
                {
                    return RenderingPlan::Apply(nvidia_shared_memory(), GPU_ON_REASON);
                }
                return RenderingPlan::Apply(
                    nvidia_x11_compositing_off(),
                    GPU_ON_OLD_NVIDIA_REASON,
                );
            }
            GpuRendering::On => {
                return RenderingPlan::Gpu {
                    force_dmabuf: nvidia_driver_loaded,
                    reason: GPU_ON_REASON,
                };
            }
            GpuRendering::Auto
                if (nvidia_driver_loaded || gpu.single_gpu == Some(SingleGpu::Amd))
                    && wayland_session
                    && !missing_appimage_gles
                    && webkit_version >= WAYLAND_GPU_MIN_VERSION =>
            {
                if gpu.unsafe_flag {
                    return RenderingPlan::Apply(
                        RenderingWorkaround::DisableDmabuf,
                        GPU_UNSAFE_REASON,
                    );
                }
                // Auto leaves a distribution's NVIDIA DMA-BUF patch in charge.
                return RenderingPlan::Gpu {
                    force_dmabuf: false,
                    reason: if nvidia_driver_loaded {
                        NVIDIA_WAYLAND_GPU_REASON
                    } else {
                        AMD_WAYLAND_GPU_REASON
                    },
                };
            }
            GpuRendering::Auto => {}
        }
    }

    // Wayland otherwise avoids FORCE_SHM (WebKit bug 315436); on X11, DISABLE_DMABUF can leave no transport before 2.54.
    if nvidia_driver_loaded {
        let reason = if missing_appimage_gles {
            NVIDIA_APPIMAGE_GLES_REASON
        } else if wayland_session {
            NVIDIA_WAYLAND_REASON
        } else if is_appimage {
            NVIDIA_APPIMAGE_X11_REASON
        } else {
            NVIDIA_REASON
        };
        // FORCE_SHM still hits the failing libepoxy path in AppImages, and needs WebKitGTK 2.44+.
        let workaround = if wayland_session
            || missing_appimage_gles
            || !supports_force_shared_memory(webkit_version)
        {
            RenderingWorkaround::DisableDmabuf
        } else if requested(false)
            || nvidia_driver_branch.is_some_and(|branch| branch >= NVIDIA_COMPOSITING_MIN_BRANCH)
        {
            nvidia_shared_memory()
        } else {
            nvidia_x11_compositing_off()
        };
        return RenderingPlan::Apply(workaround, reason);
    }

    if missing_appimage_gles {
        return RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, APPIMAGE_GLES_REASON);
    }

    if !wayland_session {
        return RenderingPlan::PreserveEnvironment;
    }

    let workaround = if is_appimage {
        // FORCE_SHM still reaches the failing libepoxy path in AppImages.
        RenderingWorkaround::DisableDmabuf
    } else if supports_force_shared_memory(webkit_version) {
        // NVIDIA is unconfirmed, so leave the library's own detection alone.
        RenderingWorkaround::ForceSharedMemory
    } else {
        // FORCE_SHM needs WebKitGTK 2.44.
        RenderingWorkaround::DisableDmabuf
    };
    RenderingPlan::Apply(workaround, WAYLAND_REASON)
}

/// A dead compositor leaves its socket and variable behind, so test connecting, as libwayland resolves it.
fn wayland_socket_connectable(
    runtime_dir: Option<OsString>,
    display: Option<OsString>,
    inherited_fd: bool,
) -> bool {
    if inherited_fd {
        return true;
    }
    let name = display.unwrap_or_else(|| DEFAULT_WAYLAND_SOCKET.into());
    let path = if std::path::Path::new(&name).is_absolute() {
        std::path::PathBuf::from(name)
    } else {
        match runtime_dir {
            Some(dir) => std::path::Path::new(&dir).join(name),
            None => return false,
        }
    };
    UnixStream::connect(path).is_ok()
}

fn wayland_socket_present() -> bool {
    wayland_socket_connectable(
        std::env::var_os("XDG_RUNTIME_DIR"),
        std::env::var_os(WAYLAND_DISPLAY),
        // An empty value is not an fd; libwayland fails the parse rather than falling back.
        std::env::var_os(WAYLAND_SOCKET).is_some_and(|fd| !fd.is_empty()),
    )
}

/// Only both listeners refusing counts as closed: a wrong "closed" leaves X11 with no transport.
fn x11_display_open(display: Option<OsString>, socket_dir: &str) -> bool {
    let Some(display) = display.filter(|display| !display.is_empty()) else {
        return false;
    };
    let text = display.to_string_lossy().into_owned();
    let Some((host, number)) = text.rsplit_once(':') else {
        return true;
    };
    let number = number.split('.').next().unwrap_or_default();
    if !matches!(host, "" | "unix")
        || number.is_empty()
        || !number.bytes().all(|b| b.is_ascii_digit())
    {
        return true; // a TCP or otherwise unusual display; not ours to judge
    }
    let path = format!("{socket_dir}/X{number}");
    if UnixStream::connect(&path).is_ok() {
        return true;
    }
    // Xorg binds the abstract name too, and on some hosts only that one is reachable.
    use std::os::linux::net::SocketAddrExt;
    std::os::unix::net::SocketAddr::from_abstract_name(path.as_bytes())
        .and_then(|address| UnixStream::connect_addr(&address))
        .is_ok()
}

/// None without the module; Some(0) when its version cannot be read, which keeps the fallback.
fn nvidia_driver_branch() -> Option<u32> {
    let path = std::path::Path::new(NVIDIA_DRIVER_VERSION_PATH);
    if !path.exists() {
        return None;
    }
    let text = std::fs::read_to_string(path).unwrap_or_default();
    Some(driver_branch(&text).unwrap_or(0))
}

fn driver_branch(text: &str) -> Option<u32> {
    let line = text
        .lines()
        .find(|line| line.starts_with("NVRM version:"))?;
    line.split_whitespace().find_map(|word| {
        let (major, rest) = word.split_once('.')?;
        let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        (digits(major) && rest.split('.').all(digits))
            .then(|| major.parse().ok())
            .flatten()
    })
}

fn gles_is_usable() -> bool {
    // Match libepoxy's runtime load, including unresolved dependencies.
    unsafe {
        let handle = libc::dlopen(GLES_V2.as_ptr().cast(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if handle.is_null() {
            false
        } else {
            libc::dlclose(handle);
            true
        }
    }
}

fn runtime_webkit_version() -> (u32, u32, u32) {
    // Reads the linked library's version without initializing GTK or a web view.
    unsafe {
        (
            webkit2gtk_sys::webkit_get_major_version(),
            webkit2gtk_sys::webkit_get_minor_version(),
            webkit2gtk_sys::webkit_get_micro_version(),
        )
    }
}

/// Only touches names an earlier launch of this tree claimed, never an operator's value.
fn release_claimed(drop: impl Fn(&str) -> bool) {
    let claimed = std::env::var_os(APPLIED_WORKAROUND).unwrap_or_default();
    for name in claimed.to_string_lossy().split(',') {
        if !name.is_empty() && drop(name) {
            std::env::remove_var(name);
        }
    }
    std::env::remove_var(APPLIED_WORKAROUND);
}

#[derive(Debug)]
pub struct RendererDecision {
    pub applied: Option<(&'static [&'static str], &'static str)>,
    pub gpu_path: Option<&'static str>,
    pub env_override: Option<&'static str>,
    pub webkit_version: (u32, u32, u32),
    pub wayland_session: bool,
    pub shared_memory_host: bool,
    pub nvidia_driver_branch: Option<u32>,
    /// None when no hardware GL evidence was needed.
    pub hardware_gl: Option<bool>,
    /// Whether the web process paints on the CPU, from the environment this launch hands it.
    pub cpu_painting: bool,
}

impl RendererDecision {
    /// A GPU path on Wayland can die with Error 71 before the window shows (WebKit bug 280210).
    pub fn wants_supervision(&self) -> bool {
        let shared_memory = self
            .applied
            .is_some_and(|(_, reason)| reason == NVIDIA_WAYLAND_SHM_REASON);
        self.wayland_session && (self.gpu_path.is_some() || shared_memory)
    }
}

fn claim(variables: &'static [&'static str]) {
    release_claimed(|name| !variables.contains(&name));
    for variable in variables {
        std::env::set_var(variable, "1");
    }
    // Claim them, so the next launch re-decides rather than reading them as overrides.
    std::env::set_var(APPLIED_WORKAROUND, variables.join(","));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureMonitor {
    Disabled,
    Operator,
    WebKitDefault,
}

impl MemoryPressureMonitor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled (WebKitGTK 2.54 crashes after dropping compiled code)",
            Self::Operator => "operator override",
            Self::WebKitDefault => "WebKit default",
        }
    }
}

fn memory_pressure_monitor_plan(
    operator_set: bool,
    webkit_version: (u32, u32, u32),
) -> MemoryPressureMonitor {
    if operator_set {
        MemoryPressureMonitor::Operator
    } else if STALE_MICROTASK_CACHE_VERSIONS.contains(&webkit_version) {
        MemoryPressureMonitor::Disabled
    } else {
        MemoryPressureMonitor::WebKitDefault
    }
}

/// Must run before GTK initialization.
pub fn configure_memory_pressure_monitor() -> MemoryPressureMonitor {
    let ours = std::env::var_os(APPLIED_MEMORY_PRESSURE_WORKAROUND).is_some();
    let operator_set = !ours && std::env::var_os(DISABLE_MEMORY_PRESSURE_MONITOR).is_some();
    let plan = memory_pressure_monitor_plan(operator_set, runtime_webkit_version());
    match plan {
        MemoryPressureMonitor::Disabled => {
            std::env::set_var(DISABLE_MEMORY_PRESSURE_MONITOR, "1");
            std::env::set_var(APPLIED_MEMORY_PRESSURE_WORKAROUND, "1");
        }
        MemoryPressureMonitor::WebKitDefault if ours => {
            // A relaunch onto a fixed WebKit (process::restart keeps env) drops our value.
            std::env::remove_var(DISABLE_MEMORY_PRESSURE_MONITOR);
            std::env::remove_var(APPLIED_MEMORY_PRESSURE_WORKAROUND);
        }
        MemoryPressureMonitor::WebKitDefault | MemoryPressureMonitor::Operator => {}
    }
    plan
}

pub fn configure_renderer(
    setting: GpuRendering,
    unsafe_flag: impl FnOnce((u32, u32, u32), bool, bool) -> bool,
) -> RendererDecision {
    let gles_usable =
        !crate::appimage_webkit::bundled_runtime(|name| std::env::var_os(name)) || gles_is_usable();
    let env = |name: &str| std::env::var_os(name);
    let webkit_version = runtime_webkit_version();
    let nvidia = nvidia_driver_branch();
    let wayland_socket = wayland_socket_present();
    let x11_open = x11_display_open(std::env::var_os(X11_DISPLAY), X11_SOCKET_DIR);
    let wayland_session = session_is_wayland(&env, wayland_socket, x11_open);
    let shared_memory_host =
        nvidia_wayland_shared_memory(&env, webkit_version, gles_usable, nvidia, wayland_session);
    let mut decision = RendererDecision {
        applied: None,
        gpu_path: None,
        env_override: env_override(&env),
        webkit_version,
        wayland_session,
        shared_memory_host,
        nvidia_driver_branch: nvidia,
        hardware_gl: None,
        cpu_painting: true,
    };
    let gpu = GpuInputs {
        setting,
        unsafe_flag: unsafe_flag(webkit_version, wayland_session, shared_memory_host),
        single_gpu: if nvidia.is_none() && setting == GpuRendering::Auto {
            single_gpu_host(
                env,
                Path::new(DEV_DIR),
                Path::new(DRM_CLASS_DIR),
                &EGL_VENDOR_DIRS.map(Path::new),
            )
        } else {
            None
        },
    };
    match rendering_plan(
        env,
        webkit_version,
        gles_usable,
        nvidia,
        wayland_socket,
        x11_open,
        gpu,
    ) {
        RenderingPlan::Apply(workaround, reason) => {
            let variables = workaround.variables();
            claim(variables);
            decision.applied = Some((variables, reason));
        }
        RenderingPlan::Gpu {
            force_dmabuf: true,
            reason,
        } => {
            claim(&[FORCE_DMABUF]);
            decision.gpu_path = Some(reason);
        }
        RenderingPlan::Gpu { reason, .. } => {
            release_claimed(|_| true);
            decision.gpu_path = Some(reason);
        }
        RenderingPlan::PreserveEnvironment => {
            // Drop the values too, or the next launch would read them as operator overrides.
            release_claimed(|_| true);
        }
    }
    // After claim/release_claimed: the web process inherits exactly this environment.
    let mut hardware_gl = None;
    decision.cpu_painting = paints_on_cpu(
        |name| std::env::var_os(name),
        webkit_version,
        gpu,
        || {
            let vendor_dirs = EGL_VENDOR_DIRS.map(Path::new);
            let evidence = hardware_gl_available(
                |name| std::env::var_os(name),
                Path::new(DEV_DIR),
                Path::new(DRM_CLASS_DIR),
                &vendor_dirs,
            );
            *hardware_gl.insert(evidence)
        },
    );
    decision.hardware_gl = hardware_gl;
    decision
}

/// The branch to warn about when On keeps compositing off on X11; unreadable is "unknown".
pub fn old_nvidia_driver_warning(branch: Option<u32>, wayland_session: bool) -> Option<String> {
    let branch =
        branch.filter(|branch| !wayland_session && *branch < NVIDIA_COMPOSITING_MIN_BRANCH)?;
    Some(if branch == 0 {
        "unknown".to_string()
    } else {
        branch.to_string()
    })
}

/// No compositing, no threaded scrolling: smooth scroll jumps (#18259). 2.54+ may keep ALWAYS, so read env too.
pub fn smooth_scrolling_enabled(policy_never: bool) -> bool {
    smooth_scrolling_with(
        policy_never,
        std::env::var_os(DISABLE_COMPOSITING).as_deref(),
    )
}

fn smooth_scrolling_with(policy_never: bool, disable_compositing: Option<&OsStr>) -> bool {
    !policy_never && !disable_compositing.is_some_and(compositing_disabled_by)
}

pub fn nvidia_driver_version_line() -> Option<String> {
    let text = std::fs::read_to_string(NVIDIA_DRIVER_VERSION_PATH).ok()?;
    let line = text.lines().next()?.trim();
    (!line.is_empty()).then(|| line.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODERN_WEBKIT: (u32, u32, u32) = (2, 44, 0);
    const LEAKING_NVIDIA_BRANCH: u32 = 580;

    fn plan_on_host(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
        nvidia_driver_loaded: bool,
    ) -> RenderingPlan {
        let live = named(vars, WAYLAND_DISPLAY);
        plan_on_host_with_socket(
            vars,
            webkit_version,
            gles_usable,
            nvidia_driver_loaded,
            live,
        )
    }

    fn plan_on_host_with_socket(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
        nvidia_driver_loaded: bool,
        wayland_socket: bool,
    ) -> RenderingPlan {
        let x11_open = named(vars, X11_DISPLAY);
        plan_on_displays(
            vars,
            webkit_version,
            gles_usable,
            nvidia_driver_loaded,
            wayland_socket,
            x11_open,
        )
    }

    fn plan_on_displays(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
        nvidia_driver_loaded: bool,
        wayland_socket: bool,
        x11_open: bool,
    ) -> RenderingPlan {
        rendering_plan(
            |name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            webkit_version,
            gles_usable,
            nvidia_driver_loaded.then_some(LEAKING_NVIDIA_BRANCH),
            wayland_socket,
            x11_open,
            GpuInputs::default(),
        )
    }

    fn plan_with_setting(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
        nvidia_driver_loaded: bool,
        gpu: GpuInputs,
    ) -> RenderingPlan {
        plan_with_setting_on_branch(
            vars,
            webkit_version,
            gles_usable,
            nvidia_driver_loaded.then_some(LEAKING_NVIDIA_BRANCH),
            gpu,
        )
    }

    fn plan_with_setting_on_branch(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
        nvidia_driver_branch: Option<u32>,
        gpu: GpuInputs,
    ) -> RenderingPlan {
        rendering_plan(
            |name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            webkit_version,
            gles_usable,
            nvidia_driver_branch,
            named(vars, WAYLAND_DISPLAY),
            named(vars, X11_DISPLAY),
            gpu,
        )
    }

    fn plan_on_graphics(vars: &[(&str, &str)], nvidia_driver_loaded: bool) -> RenderingPlan {
        let live = named(vars, WAYLAND_DISPLAY);
        rendering_plan(
            |name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            MODERN_WEBKIT,
            true,
            nvidia_driver_loaded.then_some(LEAKING_NVIDIA_BRANCH),
            live,
            named(vars, X11_DISPLAY),
            GpuInputs::default(),
        )
    }

    fn plan_on_nvidia_branch(vars: &[(&str, &str)], branch: u32) -> RenderingPlan {
        rendering_plan(
            |name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            MODERN_WEBKIT,
            true,
            Some(branch),
            named(vars, WAYLAND_DISPLAY),
            named(vars, X11_DISPLAY),
            GpuInputs::default(),
        )
    }

    #[test]
    fn nvidia_x11_from_the_minimum_branch_keeps_compositing_on() {
        let composited = RenderingWorkaround::ForceSharedMemoryOnNvidia;
        let appimage: &[(&str, &str)] = &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        let native: &[(&str, &str)] = &[(X11_DISPLAY, ":0")];
        for branch in [590, 595, 610, 615, 700] {
            assert_eq!(
                plan_on_nvidia_branch(appimage, branch),
                RenderingPlan::Apply(
                    RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage,
                    NVIDIA_APPIMAGE_X11_REASON
                )
            );
            assert_eq!(
                plan_on_nvidia_branch(native, branch),
                RenderingPlan::Apply(composited, NVIDIA_REASON)
            );
        }
        assert!(!composited.variables().contains(&DISABLE_COMPOSITING));
    }

    #[test]
    fn a_composited_appimage_uses_the_non_gl_video_sink() {
        let appimage: &[(&str, &str)] = &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        assert_eq!(
            RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage.variables(),
            &[FORCE_SHARED_MEMORY, FORCE_DMABUF, GST_DISABLE_GL_SINK]
        );
        assert!(!RenderingWorkaround::ForceSharedMemoryOnNvidia
            .variables()
            .contains(&GST_DISABLE_GL_SINK));
        let opted_out = [appimage, &[(DISABLE_COMPOSITING_SETTING, "0")]].concat();
        assert_eq!(
            plan_on_nvidia_branch(&opted_out, 580),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
        for value in ["0", "1"] {
            let operator = [appimage, &[(GST_DISABLE_GL_SINK, value)]].concat();
            assert_eq!(
                plan_on_nvidia_branch(&operator, 615),
                RenderingPlan::Apply(
                    RenderingWorkaround::ForceSharedMemoryOnNvidia,
                    NVIDIA_APPIMAGE_X11_REASON
                ),
                "{value}"
            );
        }
        let relaunched = [
            appimage,
            &[
                (GST_DISABLE_GL_SINK, "1"),
                (FORCE_SHARED_MEMORY, "1"),
                (FORCE_DMABUF, "1"),
                (
                    APPLIED_WORKAROUND,
                    "WEBKIT_DMABUF_RENDERER_FORCE_SHM,WEBKIT_FORCE_DMABUF_RENDERER,WEBKIT_GST_DISABLE_GL_SINK",
                ),
            ],
        ]
        .concat();
        assert_eq!(
            plan_on_nvidia_branch(&relaunched, 615),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
    }

    #[test]
    fn older_or_unreadable_nvidia_branches_keep_compositing_off_everywhere() {
        let native: &[(&str, &str)] = &[(X11_DISPLAY, ":0")];
        for branch in [0, 470, 580, 589] {
            assert_eq!(
                plan_on_nvidia_branch(native, branch),
                RenderingPlan::Apply(
                    RenderingWorkaround::DisableCompositingOnNvidiaX11,
                    NVIDIA_REASON
                )
            );
        }
    }

    #[test]
    fn nvidia_x11_without_compositing_disables_dmabuf_from_webkit_2_54() {
        let appimage_x11: &[(&str, &str)] =
            &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        let forced: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING_SETTING, "1")];
        for (version, expected) in [
            (
                (2, 50, 4),
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
            ),
            (
                (2, 52, 6),
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
            ),
            ((2, 54, 0), RenderingWorkaround::DisableDmabuf),
            ((2, 54, 2), RenderingWorkaround::DisableDmabuf),
        ] {
            let plan = |vars, branch, setting| match plan_with_setting_on_branch(
                vars,
                version,
                true,
                Some(branch),
                gpu(setting, false),
            ) {
                RenderingPlan::Apply(workaround, _) => workaround,
                other => panic!("{version:?}: {other:?}"),
            };
            for vars in [X11_HOST, appimage_x11] {
                assert_eq!(
                    plan(vars, 580, GpuRendering::Auto),
                    expected,
                    "Auto {version:?}"
                );
                assert_eq!(
                    plan(vars, 580, GpuRendering::On),
                    expected,
                    "On {version:?}"
                );
                assert_eq!(
                    plan(vars, 615, GpuRendering::Off),
                    expected,
                    "Off {version:?}"
                );
            }
            assert_eq!(
                plan(forced, 615, GpuRendering::Auto),
                expected,
                "forced {version:?}"
            );
            assert_eq!(
                plan(X11_HOST, 615, GpuRendering::Auto),
                RenderingWorkaround::ForceSharedMemoryOnNvidia
            );
        }
    }

    #[test]
    fn the_setting_and_operator_overrides_outrank_the_branch_gate() {
        let forced: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING_SETTING, "1")];
        assert_eq!(
            plan_on_nvidia_branch(forced, 615),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                COMPOSITING_FORCED_REASON
            )
        );
        let opted_out: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING_SETTING, "0")];
        assert_eq!(
            plan_on_nvidia_branch(opted_out, 615),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidia,
                NVIDIA_REASON
            )
        );
        let operator: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING, "1")];
        assert_eq!(
            plan_on_nvidia_branch(operator, 615),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn wayland_ignores_the_nvidia_branch() {
        let wayland: &[(&str, &str)] = &[(WAYLAND_DISPLAY, "wayland-0")];
        assert_eq!(
            plan_on_nvidia_branch(wayland, 615),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn reads_the_branch_from_both_module_flavours() {
        let open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.71.09  \
                    Release Build  (dvs-builder@U22-I3-F05-2-4)  Fri Sep  4 22:33:33 UTC 2026\n\
                    GCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1)\n";
        assert_eq!(driver_branch(open), Some(615));
        let proprietary =
            "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.173.02  Wed Jul 30 22:51:43 UTC 2026\n";
        assert_eq!(driver_branch(proprietary), Some(580));
        assert_eq!(
            driver_branch("NVRM version: NVIDIA UNIX Kernel Module  470.256\n"),
            Some(470)
        );
        assert_eq!(driver_branch("GCC version:  gcc version 13.3.0\n"), None);
        assert_eq!(driver_branch(""), None);
    }

    fn named(vars: &[(&str, &str)], variable: &str) -> bool {
        vars.iter()
            .any(|(key, value)| *key == variable && !value.is_empty())
    }

    fn plan_with_version_and_gles(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        gles_usable: bool,
    ) -> RenderingPlan {
        plan_on_host(vars, webkit_version, gles_usable, false)
    }

    fn plan_with_version(vars: &[(&str, &str)], webkit_version: (u32, u32, u32)) -> RenderingPlan {
        plan_with_version_and_gles(vars, webkit_version, true)
    }

    fn plan(vars: &[(&str, &str)]) -> RenderingPlan {
        plan_with_version(vars, MODERN_WEBKIT)
    }

    fn plan_on_nvidia(vars: &[(&str, &str)]) -> RenderingPlan {
        plan_on_host(vars, MODERN_WEBKIT, true, true)
    }

    #[test]
    fn wayland_uses_shared_memory_transport() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "wayland-0")]),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
    }

    #[test]
    fn explicit_wayland_without_a_display_variable_still_applies() {
        assert_eq!(
            plan(&[(GDK_BACKEND, "wayland")]),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
    }

    #[test]
    fn an_x11_session_off_nvidia_keeps_webkit_defaults() {
        assert_eq!(plan(&[]), RenderingPlan::PreserveEnvironment);
    }

    #[test]
    fn native_nvidia_x11_disables_compositing_like_the_appimage() {
        assert_eq!(
            plan_on_nvidia(&[]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
    }

    #[test]
    fn nvidia_appimage_under_an_explicit_x11_backend_disables_compositing() {
        assert_eq!(
            plan_on_nvidia(&[(APPIMAGE, "/tmp/Unsloth.AppImage"), (GDK_BACKEND, "x11")]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
    }

    #[test]
    fn nvidia_on_x11_below_244_keeps_the_legacy_renderer_switch() {
        assert_eq!(
            plan_on_host(&[], (2, 42, 7), true, true),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_REASON)
        );
    }

    #[test]
    fn nvidia_appimage_without_gles_reports_both_causes() {
        assert_eq!(
            plan_on_host(
                &[(APPIMAGE, "/tmp/Unsloth.AppImage")],
                MODERN_WEBKIT,
                false,
                true
            ),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableDmabuf,
                NVIDIA_APPIMAGE_GLES_REASON
            )
        );
    }

    #[test]
    fn the_distribution_force_dmabuf_opt_out_outranks_the_nvidia_default() {
        for value in ["1", "", "yes"] {
            assert_eq!(
                plan_on_nvidia(&[(FORCE_DMABUF, value)]),
                RenderingPlan::PreserveEnvironment,
                "WEBKIT_FORCE_DMABUF_RENDERER={value} must stand the workaround down"
            );
        }
    }

    #[test]
    fn force_dmabuf_does_not_defeat_the_missing_gles_fallback() {
        assert_eq!(
            plan_on_host(
                &[(FORCE_DMABUF, "1"), (APPIMAGE, "/tmp/Unsloth.AppImage")],
                MODERN_WEBKIT,
                false,
                true
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, APPIMAGE_GLES_REASON)
        );
    }

    #[test]
    fn force_dmabuf_on_wayland_keeps_the_gpu_path_under_supervision() {
        for nvidia in [true, false] {
            for appimage in [false, true] {
                let mut vars = vec![(FORCE_DMABUF, "1"), (WAYLAND_DISPLAY, "wayland-0")];
                if appimage {
                    vars.push((APPIMAGE, "/tmp/Unsloth.AppImage"));
                }
                for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
                    let label = format!("nvidia={nvidia} appimage={appimage} setting={setting:?}");
                    assert_eq!(
                        plan_with_setting(&vars, MODERN_WEBKIT, true, nvidia, gpu(setting, false)),
                        RenderingPlan::Gpu {
                            force_dmabuf: false,
                            reason: FORCE_DMABUF_REASON
                        },
                        "{label}"
                    );
                    assert_eq!(
                        plan_with_setting(&vars, MODERN_WEBKIT, true, nvidia, gpu(setting, true)),
                        RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON),
                        "{label}"
                    );
                }
            }
        }
        let x11 = [(FORCE_DMABUF, "1"), (X11_DISPLAY, ":0")];
        assert_eq!(
            plan_with_setting(
                &x11,
                MODERN_WEBKIT,
                true,
                true,
                gpu(GpuRendering::Off, true)
            ),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn a_zero_force_dmabuf_value_does_not_stand_the_workaround_down() {
        assert_eq!(
            plan_on_nvidia(&[(APPIMAGE, "/tmp/Unsloth.AppImage"), (FORCE_DMABUF, "0")]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
    }

    #[test]
    fn nvidia_on_wayland_takes_the_stronger_switch_over_shared_memory() {
        assert_eq!(
            plan_on_nvidia(&[(WAYLAND_DISPLAY, "wayland-0")]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn an_operator_force_shm_value_is_preserved_on_nvidia_too() {
        for value in ["0", "1", "", "true"] {
            assert_eq!(
                plan_on_nvidia(&[(FORCE_SHARED_MEMORY, value)]),
                RenderingPlan::PreserveEnvironment,
                "operator FORCE_SHM={value} must not be overridden on NVIDIA"
            );
        }
    }

    #[test]
    fn nvidia_relaunch_re_decides_over_its_own_inherited_force_shm() {
        assert_eq!(
            plan_on_nvidia(&[
                (WAYLAND_DISPLAY, "wayland-0"),
                (FORCE_SHARED_MEMORY, "1"),
                (APPLIED_WORKAROUND, FORCE_SHARED_MEMORY),
            ]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn a_relaunch_re_reaches_the_same_decision_it_made_first_time() {
        // process::restart inherits the environment, so the plan must be a fixed point.
        let hosts = [
            (&[][..], true),
            (&[(WAYLAND_DISPLAY, "wayland-0")][..], true),
            (&[(GDK_BACKEND, "x11")][..], true),
            (&[][..], false),
            (&[(WAYLAND_DISPLAY, "wayland-0")][..], false),
            (
                &[
                    (WAYLAND_DISPLAY, "wayland-0"),
                    (DISABLE_COMPOSITING_SETTING, "1"),
                ][..],
                true,
            ),
        ];
        for (session, nvidia) in hosts {
            let first = plan_on_host(session, MODERN_WEBKIT, true, nvidia);
            let RenderingPlan::Apply(workaround, reason) = first else {
                continue;
            };
            let mut inherited = session.to_vec();
            let claimed = workaround.variables().join(",");
            for variable in workaround.variables() {
                inherited.push((variable, "1"));
            }
            inherited.push((APPLIED_WORKAROUND, &claimed));
            assert_eq!(
                plan_on_host(&inherited, MODERN_WEBKIT, true, nvidia),
                RenderingPlan::Apply(workaround, reason),
                "relaunch drifted for session {session:?} nvidia={nvidia}"
            );
        }
    }

    // release_claimed touches the real process environment, so serialise the tests that do.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn standing_down_clears_the_value_we_set_not_only_the_claim() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::env::set_var(DISABLE_DMABUF, "1");
        std::env::set_var(APPLIED_WORKAROUND, DISABLE_DMABUF);

        release_claimed(|_| true);

        assert!(std::env::var_os(DISABLE_DMABUF).is_none());
        assert!(std::env::var_os(APPLIED_WORKAROUND).is_none());
    }

    #[test]
    fn switching_workaround_clears_only_the_variable_being_dropped() {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::env::set_var(FORCE_SHARED_MEMORY, "1");
        std::env::set_var(FORCE_DMABUF, "1");
        std::env::set_var(
            APPLIED_WORKAROUND,
            [FORCE_SHARED_MEMORY, FORCE_DMABUF].join(","),
        );

        let keep = [FORCE_DMABUF];
        release_claimed(|name| !keep.contains(&name));

        assert!(std::env::var_os(FORCE_SHARED_MEMORY).is_none());
        assert_eq!(std::env::var_os(FORCE_DMABUF), Some(OsString::from("1")));
        std::env::remove_var(FORCE_DMABUF);
    }

    #[test]
    fn a_generic_shared_memory_plan_leaves_webkits_own_nvidia_detection_alone() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "wayland-0")]),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
        assert_eq!(
            RenderingWorkaround::ForceSharedMemory.variables(),
            &[FORCE_SHARED_MEMORY]
        );
    }

    #[test]
    fn the_nvidia_shared_memory_plan_stands_down_the_distribution_patch() {
        assert_eq!(
            RenderingWorkaround::ForceSharedMemoryOnNvidia.variables(),
            &[FORCE_SHARED_MEMORY, FORCE_DMABUF]
        );
    }

    #[test]
    fn a_named_wayland_that_cannot_open_falls_through_to_the_next_backend() {
        assert_eq!(
            plan_on_nvidia(&[(GDK_BACKEND, "wayland,x11"), (X11_DISPLAY, ":0")]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
        assert_eq!(
            plan_on_host_with_socket(
                &[(GDK_BACKEND, "wayland,x11"), (X11_DISPLAY, ":0")],
                MODERN_WEBKIT,
                true,
                true,
                true
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn a_lone_named_wayland_still_takes_the_wayland_workaround() {
        assert_eq!(
            plan_on_nvidia(&[(GDK_BACKEND, "wayland")]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn the_nvidia_x11_fallback_keeps_a_nonempty_transport() {
        // On 2.50.4 and 2.52.6 isNVIDIA() returns before FORCE_SHM is read, so both must survive.
        assert_eq!(
            RenderingWorkaround::DisableCompositingOnNvidiaX11.variables(),
            &[FORCE_SHARED_MEMORY, FORCE_DMABUF, DISABLE_COMPOSITING]
        );
        assert!(!RenderingWorkaround::DisableCompositingOnNvidiaX11
            .variables()
            .contains(&DISABLE_DMABUF));
        assert_eq!(
            RenderingWorkaround::DisableDmabuf.variables(),
            &[DISABLE_DMABUF]
        );
    }

    #[test]
    fn our_own_force_dmabuf_does_not_read_back_as_an_opt_out() {
        // Older launches set it beside FORCE_SHM; a relaunch must not read it as an operator's.
        let claimed = [FORCE_SHARED_MEMORY, FORCE_DMABUF].join(",");
        let inherited = [
            (FORCE_SHARED_MEMORY, "1"),
            (FORCE_DMABUF, "1"),
            (APPLIED_WORKAROUND, claimed.as_str()),
        ];
        assert_eq!(
            plan_on_nvidia(&inherited),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
        let appimage = [&[(APPIMAGE, "/tmp/Unsloth.AppImage")], &inherited[..]].concat();
        assert_eq!(
            plan_on_nvidia(&appimage),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
    }

    #[test]
    fn a_marker_for_the_other_variable_does_not_release_force_shm() {
        assert_eq!(
            plan_on_nvidia(&[
                (FORCE_SHARED_MEMORY, "1"),
                (APPLIED_WORKAROUND, DISABLE_DMABUF),
            ]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn explicit_disable_override_preserves_force_shm_on_nvidia() {
        assert_eq!(
            plan_on_nvidia(&[(FORCE_SHARED_MEMORY, "1"), (DISABLE_DMABUF, "0")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn an_empty_wayland_display_is_not_a_wayland_session() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn an_explicit_x11_gdk_backend_wins() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "wayland-0"), (GDK_BACKEND, "x11")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn a_gdk_wildcard_selects_wayland_only_when_a_wayland_display_is_there() {
        assert_eq!(
            plan(&[(GDK_BACKEND, "*"), (WAYLAND_DISPLAY, "wayland-0")]),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
        assert_eq!(
            plan(&[(GDK_BACKEND, "*"), (X11_DISPLAY, ":0")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn an_ordered_backend_list_takes_the_first_that_opens() {
        // GDK tries entries in order, so x11,wayland runs on X11 whenever DISPLAY opens.
        assert_eq!(
            plan_on_nvidia(&[
                (GDK_BACKEND, "x11,wayland"),
                (WAYLAND_DISPLAY, "wayland-0"),
                (X11_DISPLAY, ":0"),
            ]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
        assert_eq!(
            plan_on_nvidia(&[
                (GDK_BACKEND, "wayland,x11"),
                (WAYLAND_DISPLAY, "wayland-0"),
                (X11_DISPLAY, ":0"),
            ]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
        assert_eq!(
            plan_on_nvidia(&[(GDK_BACKEND, "x11,wayland"), (WAYLAND_DISPLAY, "wayland-0")]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn backend_matching_is_exact_like_g_str_equal() {
        // g_strsplit does not trim and g_str_equal is case sensitive.
        for value in [" wayland", "Wayland", "wayland-egl"] {
            assert_eq!(
                plan(&[(GDK_BACKEND, value), (WAYLAND_DISPLAY, "wayland-0")]),
                RenderingPlan::PreserveEnvironment,
                "GDK_BACKEND={value} matches no GDK backend"
            );
        }
    }

    #[test]
    fn appimage_without_usable_gles_disables_dmabuf_on_x11() {
        assert_eq!(
            plan_with_version_and_gles(
                &[(APPIMAGE, "/tmp/Unsloth.AppImage")],
                MODERN_WEBKIT,
                false
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, APPIMAGE_GLES_REASON)
        );
    }

    #[test]
    fn native_package_without_gles_keeps_existing_x11_behavior() {
        assert_eq!(
            plan_with_version_and_gles(&[], MODERN_WEBKIT, false),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn appimage_wayland_disables_dmabuf_completely() {
        assert_eq!(
            plan(&[
                (APPIMAGE, "/tmp/Unsloth.AppImage"),
                (WAYLAND_DISPLAY, "wayland-0")
            ]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, WAYLAND_REASON)
        );
    }

    #[test]
    fn old_webkit_uses_the_legacy_renderer_switch() {
        assert_eq!(
            plan_with_version(&[(WAYLAND_DISPLAY, "wayland-0")], (2, 42, 7)),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, WAYLAND_REASON)
        );
    }

    #[test]
    fn webkit_244_uses_force_shm() {
        assert_eq!(
            plan_with_version(&[(WAYLAND_DISPLAY, "wayland-0")], (2, 44, 0)),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
    }

    #[test]
    fn an_explicit_force_shm_value_is_preserved() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "wayland-0"), (FORCE_SHARED_MEMORY, "0")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn the_legacy_dmabuf_override_is_preserved() {
        assert_eq!(
            plan(&[(WAYLAND_DISPLAY, "wayland-0"), (DISABLE_DMABUF, "1")]),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn an_unset_gdk_backend_follows_the_default_socket() {
        assert_eq!(
            plan_on_host_with_socket(&[(X11_DISPLAY, ":0")], MODERN_WEBKIT, true, true, true),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
        assert_eq!(
            plan_on_host_with_socket(&[(X11_DISPLAY, ":0")], MODERN_WEBKIT, true, true, false),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
    }

    fn socket_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("unsloth-wl-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_listening_wayland_socket_is_a_wayland_session() {
        let dir = socket_dir("live");
        let _listener =
            std::os::unix::net::UnixListener::bind(dir.join(DEFAULT_WAYLAND_SOCKET)).unwrap();
        assert!(wayland_socket_connectable(
            Some(dir.clone().into()),
            None,
            false
        ));
        assert!(wayland_socket_connectable(
            Some(dir.clone().into()),
            Some(DEFAULT_WAYLAND_SOCKET.into()),
            false
        ));
        assert!(wayland_socket_connectable(
            None,
            Some(dir.join(DEFAULT_WAYLAND_SOCKET).into()),
            false
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stale_wayland_socket_is_not_a_wayland_session() {
        let dir = socket_dir("stale");
        let socket = dir.join(DEFAULT_WAYLAND_SOCKET);
        std::os::unix::net::UnixListener::bind(&socket).unwrap();
        assert!(socket.exists());
        for display in [None, Some(OsString::from(DEFAULT_WAYLAND_SOCKET))] {
            assert!(!wayland_socket_connectable(
                Some(dir.clone().into()),
                display,
                false
            ));
        }
        assert!(!wayland_socket_connectable(None, None, false));
        assert!(!wayland_socket_connectable(
            None,
            Some(DEFAULT_WAYLAND_SOCKET.into()),
            false
        ));
        assert!(wayland_socket_connectable(None, None, true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // libwayland falls back to wayland-0 on unset, not on empty.
    #[test]
    fn an_explicitly_empty_wayland_display_is_not_the_default_socket() {
        let dir = socket_dir("empty-display");
        let _listener =
            std::os::unix::net::UnixListener::bind(dir.join(DEFAULT_WAYLAND_SOCKET)).unwrap();
        assert!(wayland_socket_connectable(
            Some(dir.clone().into()),
            None,
            false
        ));
        assert!(!wayland_socket_connectable(
            Some(dir.clone().into()),
            Some(OsString::new()),
            false
        ));
        assert!(!wayland_socket_connectable(
            None,
            Some(OsString::new()),
            false
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_local_x_display_that_answers_nothing_reads_as_closed() {
        let dir = socket_dir("x11");
        let sockets = dir.to_string_lossy().into_owned();
        let probe = |display: &str| x11_display_open(Some(display.into()), &sockets);

        assert!(!x11_display_open(None, &sockets));
        assert!(!x11_display_open(Some(OsString::new()), &sockets));
        assert!(!probe(":0"));
        let _listener = std::os::unix::net::UnixListener::bind(dir.join("X0")).unwrap();
        assert!(probe(":0"));
        assert!(probe(":0.1"), "the screen suffix is not part of the socket");
        use std::os::linux::net::SocketAddrExt;
        let abstract_name =
            std::os::unix::net::SocketAddr::from_abstract_name(format!("{sockets}/X1")).unwrap();
        let _abstract = std::os::unix::net::UnixListener::bind_addr(&abstract_name).unwrap();
        assert!(probe(":1"));
        assert!(!probe(":2"));
        assert!(probe("somehost:2"));
        assert!(probe(":abc"));
        assert!(probe("/tmp/.X11-unix/X2"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dead_x_server_lets_an_x11_first_order_fall_through_to_wayland() {
        let session = &[(GDK_BACKEND, "x11,wayland"), (X11_DISPLAY, ":0")];
        assert_eq!(
            plan_on_displays(session, MODERN_WEBKIT, true, true, true, false),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
        assert_eq!(
            plan_on_displays(session, MODERN_WEBKIT, true, true, true, true),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
    }

    #[test]
    fn a_dead_compositor_named_by_wayland_display_falls_back_to_x11() {
        let session = &[(WAYLAND_DISPLAY, "wayland-0"), (X11_DISPLAY, ":0")];
        assert_eq!(
            plan_on_host_with_socket(session, MODERN_WEBKIT, true, true, false),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
        assert_eq!(
            plan_on_host_with_socket(session, MODERN_WEBKIT, true, false, false),
            RenderingPlan::PreserveEnvironment
        );
    }

    const WAYLAND: &[(&str, &str)] = &[(WAYLAND_DISPLAY, "wayland-0")];

    #[test]
    fn wayland_nvidia_hosts_get_the_dmabuf_workaround_whatever_the_gpu_mix() {
        // 13875 crashed with Error 71 under compositing off alone.
        assert_eq!(
            plan_on_graphics(WAYLAND, true),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    #[test]
    fn forcing_compositing_off_on_nvidia_wayland_keeps_dmabuf_off() {
        // On 2.54, compositing off alone still renders over DMA-BUF and hits Error 71 (#13875).
        let forced: &[(&str, &str)] = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (DISABLE_COMPOSITING_SETTING, "1"),
        ];
        assert_eq!(
            plan_on_graphics(forced, true),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaWayland,
                COMPOSITING_FORCED_REASON
            )
        );
        assert_eq!(
            RenderingWorkaround::DisableCompositingOnNvidiaWayland.variables(),
            &[DISABLE_DMABUF, DISABLE_COMPOSITING]
        );
        let standing_down: &[(&str, &str)] = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (DISABLE_COMPOSITING_SETTING, "1"),
            (FORCE_DMABUF, "1"),
        ];
        assert_eq!(
            plan_on_graphics(standing_down, true),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositing,
                COMPOSITING_FORCED_REASON
            )
        );
    }

    #[test]
    fn nvidia_x11_takes_its_dedicated_compositing_fallback() {
        let appimage: &[(&str, &str)] = &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        assert_eq!(
            plan_on_graphics(appimage, true),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
        let native: &[(&str, &str)] = &[(X11_DISPLAY, ":0")];
        assert_eq!(
            plan_on_graphics(native, true),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
    }

    #[test]
    fn the_setting_settles_a_report_without_a_new_predicate() {
        let forced: &[(&str, &str)] = &[(DISABLE_COMPOSITING_SETTING, "1")];
        assert_eq!(
            plan_on_graphics(forced, false),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositing,
                COMPOSITING_FORCED_REASON
            )
        );
        let off: &[(&str, &str)] = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (DISABLE_COMPOSITING_SETTING, "0"),
        ];
        assert_eq!(
            plan_on_graphics(off, true),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );

        let nvidia_x11_off: &[(&str, &str)] = &[
            (APPIMAGE, "/tmp/Unsloth.AppImage"),
            (DISABLE_COMPOSITING_SETTING, "0"),
        ];
        assert_eq!(
            plan_on_graphics(nvidia_x11_off, true),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage,
                NVIDIA_APPIMAGE_X11_REASON
            )
        );
        let native_off: &[(&str, &str)] = &[(DISABLE_COMPOSITING_SETTING, "0")];
        assert_eq!(
            plan_on_graphics(native_off, true),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidia,
                NVIDIA_REASON
            )
        );
    }

    #[test]
    fn the_setting_reads_the_spellings_people_write() {
        for off in ["0", "false", "no", "off", "FALSE", "Off", " 0 ", "\tno\n"] {
            assert_eq!(
                plan_on_graphics(&[(DISABLE_COMPOSITING_SETTING, off)], true),
                RenderingPlan::Apply(
                    RenderingWorkaround::ForceSharedMemoryOnNvidia,
                    NVIDIA_REASON
                ),
                "{off:?} should keep compositing"
            );
        }
        for on in ["1", "true", "yes", "on", "TRUE", "On", " 1 "] {
            assert_eq!(
                plan_on_graphics(&[(DISABLE_COMPOSITING_SETTING, on)], false),
                RenderingPlan::Apply(
                    RenderingWorkaround::DisableCompositing,
                    COMPOSITING_FORCED_REASON
                ),
                "{on:?} should force the workaround"
            );
        }
        for unknown in ["", "maybe", "2", "-1", "enabled"] {
            assert_eq!(
                plan_on_graphics(&[(DISABLE_COMPOSITING_SETTING, unknown)], true),
                plan_on_graphics(&[], true),
                "{unknown:?} should not read as an instruction"
            );
        }
    }

    #[test]
    fn forcing_the_nvidia_x11_workaround_keeps_its_transport_fallback() {
        let forced: &[(&str, &str)] = &[
            (APPIMAGE, "/tmp/Unsloth.AppImage"),
            (DISABLE_COMPOSITING_SETTING, "1"),
        ];
        let native: &[(&str, &str)] = &[(DISABLE_COMPOSITING_SETTING, "1")];
        for vars in [forced, native] {
            assert_eq!(
                plan_on_graphics(vars, true),
                RenderingPlan::Apply(
                    RenderingWorkaround::DisableCompositingOnNvidiaX11,
                    COMPOSITING_FORCED_REASON
                )
            );
        }
    }

    #[test]
    fn an_operator_who_set_the_variable_keeps_their_environment() {
        let theirs: &[(&str, &str)] = &[(WAYLAND_DISPLAY, "wayland-0"), (DISABLE_COMPOSITING, "1")];
        assert_eq!(
            plan_on_graphics(theirs, false),
            RenderingPlan::PreserveEnvironment
        );
        let theirs_x11: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING, "1")];
        assert_eq!(
            plan_on_graphics(theirs_x11, true),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn operator_compositing_off_on_nvidia_wayland_still_gets_dmabuf_off() {
        let theirs: &[(&str, &str)] = &[(WAYLAND_DISPLAY, "wayland-0"), (DISABLE_COMPOSITING, "1")];
        let expected = RenderingPlan::Apply(
            RenderingWorkaround::DisableDmabuf,
            NVIDIA_WAYLAND_OPERATOR_COMPOSITING_REASON,
        );
        assert_eq!(plan_on_graphics(theirs, true), expected);

        let relaunch: &[(&str, &str)] = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (DISABLE_COMPOSITING, "1"),
            (DISABLE_DMABUF, "1"),
            (APPLIED_WORKAROUND, DISABLE_DMABUF),
        ];
        assert_eq!(plan_on_graphics(relaunch, true), expected);

        for (name, value) in [
            (DISABLE_DMABUF, "0"),
            (FORCE_SHARED_MEMORY, "1"),
            (FORCE_DMABUF, "1"),
        ] {
            let vars: &[(&str, &str)] = &[
                (WAYLAND_DISPLAY, "wayland-0"),
                (DISABLE_COMPOSITING, "1"),
                (name, value),
            ];
            assert_eq!(
                plan_on_graphics(vars, true),
                RenderingPlan::PreserveEnvironment,
                "{name}={value}"
            );
        }
    }

    #[test]
    fn compositing_values_webkit_reads_as_on_keep_the_environment() {
        for value in ["0", ""] {
            for nvidia in [true, false] {
                let wayland: &[(&str, &str)] =
                    &[(WAYLAND_DISPLAY, "wayland-0"), (DISABLE_COMPOSITING, value)];
                assert_eq!(
                    plan_on_graphics(wayland, nvidia),
                    RenderingPlan::PreserveEnvironment,
                    "Wayland, nvidia={nvidia}, {DISABLE_COMPOSITING}={value:?}"
                );
                let x11: &[(&str, &str)] = &[(X11_DISPLAY, ":0"), (DISABLE_COMPOSITING, value)];
                assert_eq!(
                    plan_on_graphics(x11, nvidia),
                    RenderingPlan::PreserveEnvironment,
                    "X11, nvidia={nvidia}, {DISABLE_COMPOSITING}={value:?}"
                );
            }
        }
    }

    #[test]
    fn compositing_values_webkit_reads_as_off_keep_dmabuf_off_on_nvidia_wayland() {
        for value in ["1", "00", " 0", "0 ", "false", "no"] {
            assert!(compositing_disabled_by(OsStr::new(value)), "{value:?}");
            let vars: &[(&str, &str)] =
                &[(WAYLAND_DISPLAY, "wayland-0"), (DISABLE_COMPOSITING, value)];
            assert_eq!(
                plan_on_graphics(vars, true),
                RenderingPlan::Apply(
                    RenderingWorkaround::DisableDmabuf,
                    NVIDIA_WAYLAND_OPERATOR_COMPOSITING_REASON,
                ),
                "{DISABLE_COMPOSITING}={value:?}"
            );
        }
        assert!(!compositing_disabled_by(OsStr::new("0")));
        assert!(!compositing_disabled_by(OsStr::new("")));
    }

    #[test]
    fn our_own_compositing_zero_is_not_read_back_as_an_operator_override() {
        let vars: &[(&str, &str)] = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (DISABLE_COMPOSITING, "0"),
            (APPLIED_WORKAROUND, DISABLE_COMPOSITING),
        ];
        assert_eq!(
            plan_on_graphics(vars, true),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON)
        );
    }

    const WEBKIT_2_54: (u32, u32, u32) = (2, 54, 2);
    const WEBKIT_2_53: (u32, u32, u32) = (2, 53, 99);
    const WEBKIT_BUNDLED: (u32, u32, u32) = (2, 50, 4);
    const WAYLAND_HOST: &[(&str, &str)] = &[(WAYLAND_DISPLAY, "wayland-0")];
    const X11_HOST: &[(&str, &str)] = &[(X11_DISPLAY, ":0")];
    const APPIMAGE_WAYLAND_HOST: &[(&str, &str)] = &[
        (WAYLAND_DISPLAY, "wayland-0"),
        (APPIMAGE, "/tmp/Unsloth.AppImage"),
    ];

    fn gpu(setting: GpuRendering, unsafe_flag: bool) -> GpuInputs {
        GpuInputs {
            setting,
            unsafe_flag,
            single_gpu: None,
        }
    }

    fn amd(setting: GpuRendering, unsafe_flag: bool) -> GpuInputs {
        GpuInputs {
            single_gpu: Some(SingleGpu::Amd),
            ..gpu(setting, unsafe_flag)
        }
    }

    #[test]
    fn only_a_lone_discrete_xe_render_node_qualifies() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let class = root.path();
        let detect = || single_gpu_host(|_| None, class, class, &[]);
        let node = class.join("renderD128");
        std::fs::create_dir(class.join("card0")).unwrap();
        std::fs::create_dir(&node).unwrap();
        for (slot, expected) in [
            ("0000:00:02.0", None),
            ("0000:03:00.0", Some(SingleGpu::IntelXe)),
        ] {
            let pci = class.join(slot);
            std::fs::create_dir(&pci).unwrap();
            symlink(&pci, node.join("device")).unwrap();
            assert_eq!(detect(), None);
            symlink("/sys/bus/pci/drivers/xe", pci.join("driver")).unwrap();
            assert_eq!(detect(), expected);
            std::fs::remove_file(node.join("device")).unwrap();
        }
        symlink(class.join("0000:03:00.0"), node.join("device")).unwrap();
        std::fs::create_dir(class.join("renderD129")).unwrap();
        assert_eq!(
            detect(),
            None,
            "even an unidentified second GPU rules it out"
        );
    }

    #[test]
    fn single_xe_auto_matches_off_without_overriding_the_operator() {
        use GpuRendering::*;
        let xe = |setting| GpuInputs {
            single_gpu: Some(SingleGpu::IntelXe),
            ..gpu(setting, false)
        };
        for host in [X11_HOST, WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
            for version in [(2, 42, 0), (2, 52, 6), WEBKIT_2_54] {
                let plan = |gpu| plan_with_setting(host, version, true, false, gpu);
                let RenderingPlan::Apply(off, _) = plan(gpu(Off, false)) else {
                    panic!()
                };
                assert_eq!(plan(xe(Auto)), RenderingPlan::Apply(off, INTEL_XE_REASON));
                for setting in [On, Off] {
                    assert_eq!(plan(xe(setting)), plan(gpu(setting, false)));
                }
            }
        }
        for key in [
            DISABLE_DMABUF,
            FORCE_SHARED_MEMORY,
            DISABLE_COMPOSITING,
            DISABLE_COMPOSITING_SETTING,
            FORCE_DMABUF,
        ] {
            let vars = [(X11_DISPLAY, ":0"), (key, "1")];
            let plan = |gpu| plan_with_setting(&vars, WEBKIT_2_54, true, false, gpu);
            assert_eq!(plan(xe(Auto)), plan(GpuInputs::default()), "{key}");
        }
    }

    #[test]
    fn auto_keeps_the_gpu_path_on_amd_wayland_from_webkit_2_54_2() {
        let auto = amd(GpuRendering::Auto, false);
        for vars in [WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
            for version in [WEBKIT_2_54, (2, 54, 3), (2, 56, 0)] {
                assert_eq!(
                    plan_with_setting(vars, version, true, false, auto),
                    RenderingPlan::Gpu {
                        force_dmabuf: false,
                        reason: AMD_WAYLAND_GPU_REASON
                    },
                    "{version:?} {vars:?}"
                );
            }
            assert_eq!(
                plan_with_setting(
                    vars,
                    WEBKIT_2_54,
                    true,
                    false,
                    amd(GpuRendering::Auto, true)
                ),
                RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON)
            );
        }
    }

    #[test]
    fn auto_on_amd_keeps_todays_plan_elsewhere() {
        let x11 = &[
            (WAYLAND_DISPLAY, "wayland-0"),
            (GDK_BACKEND, "x11"),
            (X11_DISPLAY, ":0"),
        ];
        let operator = &[(WAYLAND_DISPLAY, "wayland-0"), (FORCE_SHARED_MEMORY, "1")];
        let mut cases: Vec<(&[(&str, &str)], (u32, u32, u32), bool)> = vec![
            (X11_HOST, WEBKIT_2_54, true),
            (x11, WEBKIT_2_54, true),
            (operator, WEBKIT_2_54, true),
            (APPIMAGE_WAYLAND_HOST, WEBKIT_2_54, false),
        ];
        for version in [(2, 54, 1), (2, 54, 0), WEBKIT_BUNDLED, (2, 42, 0)] {
            cases.push((WAYLAND_HOST, version, true));
            cases.push((APPIMAGE_WAYLAND_HOST, version, true));
        }
        for (vars, version, gles) in cases {
            assert_eq!(
                plan_with_setting(vars, version, gles, false, amd(GpuRendering::Auto, false)),
                plan_on_host(vars, version, gles, false),
                "{vars:?} {version:?}"
            );
        }
    }

    #[test]
    fn only_one_usable_amdgpu_node_counts_as_amd() {
        let root = tempfile::tempdir().unwrap();
        let (dev, class, vendors) = (
            root.path().join("dev"),
            root.path().join("class"),
            root.path().join("vendors"),
        );
        for dir in [&dev.join("dri"), &class, &vendors] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(
            vendors.join("50_mesa.json"),
            r#"{"ICD": {"library_path": "libEGL_mesa.so.0"}}"#,
        )
        .unwrap();
        let node = |name: &str, driver: &str| {
            let device = class.join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            std::os::unix::fs::symlink(
                format!("/sys/bus/pci/drivers/{driver}"),
                device.join("driver"),
            )
            .unwrap();
        };
        let single_amd =
            || single_gpu_host(|_| None, &dev, &class, &[&vendors]) == Some(SingleGpu::Amd);
        assert!(!single_amd(), "no GPU");
        node("card1", "simple-framebuffer");
        node("renderD128", "amdgpu");
        assert!(!single_amd(), "no accessible device");
        std::fs::write(dev.join("dri/renderD128"), "").unwrap();
        assert!(single_amd());
        assert!(
            single_gpu_host(
                |name| (name == "LIBGL_ALWAYS_SOFTWARE").then(|| "1".into()),
                &dev,
                &class,
                &[&vendors]
            )
            .is_none(),
            "software GL was requested"
        );
        for second in ["amdgpu", "i915"] {
            node("renderD129", second);
            assert!(!single_amd(), "second GPU: {second}");
            std::fs::remove_dir_all(class.join("renderD129")).unwrap();
        }
        assert!(single_amd());
        std::fs::remove_dir_all(class.join("renderD128")).unwrap();
        node("renderD128", "i915");
        assert!(!single_amd(), "not AMD");
    }

    const NVIDIA_620: Option<u32> = Some(620);

    #[test]
    fn the_bundled_webkit_composites_through_shared_memory_on_nvidia_wayland() {
        for setting in [GpuRendering::Auto, GpuRendering::On] {
            for branch in [NVIDIA_COMPOSITING_MIN_BRANCH, 610, 620] {
                let plan = |vars: &[(&str, &str)], flag| {
                    plan_with_setting_on_branch(
                        vars,
                        WEBKIT_BUNDLED,
                        true,
                        Some(branch),
                        gpu(setting, flag),
                    )
                };
                let expected = RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage;
                assert_eq!(
                    plan(APPIMAGE_WAYLAND_HOST, false),
                    RenderingPlan::Apply(expected, NVIDIA_WAYLAND_SHM_REASON),
                    "{setting:?} {branch}"
                );
                assert_eq!(
                    plan(APPIMAGE_WAYLAND_HOST, true),
                    RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON)
                );
                let claimed = expected.variables().join(",");
                let mut inherited = APPIMAGE_WAYLAND_HOST.to_vec();
                inherited.extend(expected.variables().iter().map(|name| (*name, "1")));
                inherited.push((APPLIED_WORKAROUND, &claimed));
                assert_eq!(
                    plan(&inherited, false),
                    RenderingPlan::Apply(expected, NVIDIA_WAYLAND_SHM_REASON),
                    "a relaunch keeps the plan"
                );
            }
        }
    }

    #[test]
    fn nvidia_shared_memory_on_wayland_is_only_for_the_bundled_webkit_and_recent_drivers() {
        let host_runtime = &[
            APPIMAGE_WAYLAND_HOST,
            &[(crate::appimage_webkit::MODE_ENV, "host")],
        ]
        .concat();
        let x11 = &[
            APPIMAGE_WAYLAND_HOST,
            &[(GDK_BACKEND, "x11"), (X11_DISPLAY, ":0")],
        ]
        .concat();
        let forced = &[APPIMAGE_WAYLAND_HOST, &[(FORCE_DMABUF, "1")]].concat();
        let cases: [(&[(&str, &str)], (u32, u32, u32), bool, Option<u32>); 9] = [
            (WAYLAND_HOST, WEBKIT_BUNDLED, true, NVIDIA_620),
            (host_runtime, WEBKIT_BUNDLED, true, NVIDIA_620),
            (x11, WEBKIT_BUNDLED, true, NVIDIA_620),
            (forced, WEBKIT_BUNDLED, true, NVIDIA_620),
            (APPIMAGE_WAYLAND_HOST, WEBKIT_2_54, true, NVIDIA_620),
            (APPIMAGE_WAYLAND_HOST, (2, 42, 0), true, NVIDIA_620),
            (APPIMAGE_WAYLAND_HOST, WEBKIT_BUNDLED, false, NVIDIA_620),
            (
                APPIMAGE_WAYLAND_HOST,
                WEBKIT_BUNDLED,
                true,
                Some(LEAKING_NVIDIA_BRANCH),
            ),
            (APPIMAGE_WAYLAND_HOST, WEBKIT_BUNDLED, true, None),
        ];
        for (vars, version, gles, branch) in cases {
            for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
                let plan =
                    plan_with_setting_on_branch(vars, version, gles, branch, gpu(setting, false));
                assert!(
                    !matches!(plan, RenderingPlan::Apply(_, NVIDIA_WAYLAND_SHM_REASON)),
                    "{setting:?} {vars:?} {version:?} {gles} {branch:?}"
                );
            }
        }
        assert_eq!(
            plan_with_setting_on_branch(
                APPIMAGE_WAYLAND_HOST,
                WEBKIT_BUNDLED,
                true,
                NVIDIA_620,
                gpu(GpuRendering::Off, false)
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_OFF_REASON)
        );
    }

    #[test]
    fn the_crash_flag_key_follows_the_path_the_plan_takes() {
        let sessions: [(&[(&str, &str)], bool); 3] = [
            (WAYLAND_HOST, true),
            (APPIMAGE_WAYLAND_HOST, true),
            (&[(APPIMAGE, "/x.AppImage"), (X11_DISPLAY, ":0")], false),
        ];
        let extras: [&[(&str, &str)]; 8] = [
            &[],
            &[(crate::appimage_webkit::MODE_ENV, "host")],
            &[(FORCE_DMABUF, "1")],
            &[(FORCE_DMABUF, "0")],
            &[(DISABLE_DMABUF, "1")],
            &[(FORCE_SHARED_MEMORY, "1")],
            &[(DISABLE_COMPOSITING_SETTING, "1")],
            &[(DISABLE_COMPOSITING_SETTING, "0")],
        ];
        let mut supervised = 0;
        for (session, wayland) in sessions {
            for extra in extras {
                let vars = [session, extra].concat();
                let env = |name: &str| {
                    let found = vars.iter().rev().find(|(key, _)| *key == name);
                    found.map(|(_, value)| OsString::from(value))
                };
                for version in [(2, 42, 0), WEBKIT_BUNDLED, (2, 54, 1), WEBKIT_2_54] {
                    for branch in [None, Some(0), Some(LEAKING_NVIDIA_BRANCH), NVIDIA_620] {
                        for gles in [true, false] {
                            let host =
                                nvidia_wayland_shared_memory(&env, version, gles, branch, wayland);
                            for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off]
                            {
                                let plan = |flag| {
                                    let inputs = gpu(setting, flag);
                                    plan_with_setting_on_branch(
                                        &vars, version, gles, branch, inputs,
                                    )
                                };
                                let cell =
                                    format!("{vars:?} {version:?} {branch:?} {gles} {setting:?}");
                                match plan(false) {
                                    RenderingPlan::Apply(_, NVIDIA_WAYLAND_SHM_REASON) => {
                                        supervised += 1;
                                        assert!(host, "{cell}");
                                        assert_eq!(
                                            plan(true),
                                            RenderingPlan::Apply(
                                                RenderingWorkaround::DisableDmabuf,
                                                GPU_UNSAFE_REASON
                                            ),
                                            "{cell}"
                                        );
                                    }
                                    RenderingPlan::Gpu { .. } => assert!(!host, "{cell}"),
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(supervised, 8);
    }

    #[test]
    fn auto_keeps_the_gpu_path_on_nvidia_wayland_from_webkit_2_54_2() {
        for vars in [WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
            for version in [WEBKIT_2_54, (2, 54, 3), (2, 56, 0)] {
                assert_eq!(
                    plan_with_setting(vars, version, true, true, GpuInputs::default()),
                    RenderingPlan::Gpu {
                        force_dmabuf: false,
                        reason: NVIDIA_WAYLAND_GPU_REASON
                    },
                    "{version:?} {vars:?}"
                );
            }
            // 2.54.0 and 2.54.1 crash at launch with Error 71 under explicit sync (bug 280210).
            for version in [(2, 54, 0), (2, 54, 1)] {
                assert_eq!(
                    plan_with_setting(vars, version, true, true, GpuInputs::default()),
                    RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON),
                    "{version:?} {vars:?}"
                );
            }
        }
    }

    #[test]
    fn auto_below_2_54_2_keeps_todays_nvidia_wayland_workaround() {
        for version in [
            (2, 54, 1),
            (2, 54, 0),
            WEBKIT_2_53,
            WEBKIT_BUNDLED,
            MODERN_WEBKIT,
        ] {
            for vars in [WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
                assert_eq!(
                    plan_with_setting(vars, version, true, true, GpuInputs::default()),
                    RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, NVIDIA_WAYLAND_REASON),
                    "{version:?} {vars:?}"
                );
            }
        }
    }

    #[test]
    fn auto_off_nvidia_or_off_wayland_matches_the_plan_without_a_setting() {
        let hosts: &[&[(&str, &str)]] = &[
            WAYLAND_HOST,
            X11_HOST,
            APPIMAGE_WAYLAND_HOST,
            &[(X11_DISPLAY, ":0"), (APPIMAGE, "/tmp/Unsloth.AppImage")],
            &[
                (WAYLAND_DISPLAY, "wayland-0"),
                (GDK_BACKEND, "x11"),
                (X11_DISPLAY, ":0"),
            ],
        ];
        for vars in hosts {
            for version in [WEBKIT_2_54, WEBKIT_BUNDLED, (2, 42, 0)] {
                for gles in [true, false] {
                    for nvidia in [false, true] {
                        if nvidia
                            && named(vars, WAYLAND_DISPLAY)
                            && !vars.contains(&(GDK_BACKEND, "x11"))
                            && version == WEBKIT_2_54
                            && (gles || !named(vars, APPIMAGE))
                        {
                            continue;
                        }
                        for unsafe_flag in [false, true] {
                            assert_eq!(
                                plan_with_setting(vars, version, gles, nvidia, gpu(GpuRendering::Auto, unsafe_flag)),
                                plan_on_host(vars, version, gles, nvidia),
                                "{vars:?} {version:?} gles={gles} nvidia={nvidia} flag={unsafe_flag}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_crash_flag_sends_auto_and_on_to_the_cpu_path() {
        for setting in [GpuRendering::Auto, GpuRendering::On] {
            assert_eq!(
                plan_with_setting(WAYLAND_HOST, WEBKIT_2_54, true, true, gpu(setting, true)),
                RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_UNSAFE_REASON),
                "{setting:?}"
            );
        }
        assert_eq!(
            plan_with_setting(
                WAYLAND_HOST,
                WEBKIT_2_54,
                true,
                true,
                gpu(GpuRendering::Off, true)
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_OFF_REASON)
        );
    }

    #[test]
    fn on_forces_the_gpu_path_and_stands_the_distribution_patch_down_on_nvidia() {
        for version in [WEBKIT_BUNDLED, WEBKIT_2_54] {
            for vars in [WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
                assert_eq!(
                    plan_with_setting(vars, version, true, true, gpu(GpuRendering::On, false)),
                    RenderingPlan::Gpu {
                        force_dmabuf: true,
                        reason: GPU_ON_REASON
                    }
                );
                assert_eq!(
                    plan_with_setting(vars, version, true, false, gpu(GpuRendering::On, false)),
                    RenderingPlan::Gpu {
                        force_dmabuf: false,
                        reason: GPU_ON_REASON
                    }
                );
            }
        }
        assert_eq!(
            plan_with_setting(
                X11_HOST,
                MODERN_WEBKIT,
                true,
                false,
                gpu(GpuRendering::On, false)
            ),
            RenderingPlan::Gpu {
                force_dmabuf: false,
                reason: GPU_ON_REASON
            }
        );
    }

    #[test]
    fn on_nvidia_x11_below_the_minimum_branch_keeps_compositing_off() {
        let appimage_x11: &[(&str, &str)] =
            &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        for vars in [X11_HOST, appimage_x11] {
            for branch in [0, 580, 589] {
                assert_eq!(
                    plan_with_setting_on_branch(
                        vars,
                        MODERN_WEBKIT,
                        true,
                        Some(branch),
                        gpu(GpuRendering::On, false)
                    ),
                    RenderingPlan::Apply(
                        RenderingWorkaround::DisableCompositingOnNvidiaX11,
                        GPU_ON_OLD_NVIDIA_REASON
                    ),
                    "{branch} {vars:?}"
                );
            }
        }
        assert_eq!(
            old_nvidia_driver_warning(Some(580), false).as_deref(),
            Some("580")
        );
        assert_eq!(
            old_nvidia_driver_warning(Some(0), false).as_deref(),
            Some("unknown")
        );
        assert_eq!(old_nvidia_driver_warning(Some(590), false), None);
        assert_eq!(old_nvidia_driver_warning(Some(580), true), None);
        assert_eq!(old_nvidia_driver_warning(None, false), None);
    }

    #[test]
    fn on_nvidia_x11_keeps_gpu_compositing_over_shared_memory() {
        assert_eq!(
            plan_with_setting_on_branch(
                X11_HOST,
                MODERN_WEBKIT,
                true,
                Some(615),
                gpu(GpuRendering::On, false)
            ),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidia,
                GPU_ON_REASON
            )
        );
        // The AppImage composites too, so it gets the non-GL video sink its GStreamer needs.
        let appimage_x11: &[(&str, &str)] =
            &[(APPIMAGE, "/tmp/Unsloth.AppImage"), (X11_DISPLAY, ":0")];
        assert_eq!(
            plan_with_setting_on_branch(
                appimage_x11,
                MODERN_WEBKIT,
                true,
                Some(615),
                gpu(GpuRendering::On, false)
            ),
            RenderingPlan::Apply(
                RenderingWorkaround::ForceSharedMemoryOnNvidiaAppImage,
                GPU_ON_REASON
            )
        );
        // Below 2.44 there is no SHM switch, so On is WebKit's own default there.
        assert_eq!(
            plan_with_setting(
                X11_HOST,
                (2, 42, 0),
                true,
                true,
                gpu(GpuRendering::On, false)
            ),
            RenderingPlan::Gpu {
                force_dmabuf: true,
                reason: GPU_ON_REASON
            }
        );
    }

    #[test]
    fn off_takes_the_cpu_path_without_stranding_x11() {
        for nvidia in [false, true] {
            for vars in [WAYLAND_HOST, APPIMAGE_WAYLAND_HOST] {
                assert_eq!(
                    plan_with_setting(
                        vars,
                        WEBKIT_2_54,
                        true,
                        nvidia,
                        gpu(GpuRendering::Off, false)
                    ),
                    RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_OFF_REASON)
                );
            }
        }
        assert_eq!(
            plan_with_setting(
                X11_HOST,
                MODERN_WEBKIT,
                true,
                true,
                gpu(GpuRendering::Off, false)
            ),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                GPU_OFF_REASON
            )
        );
        assert_eq!(
            plan_with_setting(
                X11_HOST,
                MODERN_WEBKIT,
                true,
                false,
                gpu(GpuRendering::Off, false)
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableCompositingOnX11, GPU_OFF_REASON)
        );
        assert_eq!(
            RenderingWorkaround::DisableCompositingOnX11.variables(),
            &[FORCE_SHARED_MEMORY, DISABLE_COMPOSITING]
        );
        // No SHM switch below 2.44: the renderer switch is the only CPU path there.
        assert_eq!(
            plan_with_setting(
                X11_HOST,
                (2, 42, 0),
                true,
                false,
                gpu(GpuRendering::Off, false)
            ),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, GPU_OFF_REASON)
        );
    }

    #[test]
    fn a_missing_gles_library_outranks_every_setting() {
        let vars = APPIMAGE_WAYLAND_HOST;
        for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
            assert_eq!(
                plan_with_setting(vars, WEBKIT_2_54, false, true, gpu(setting, false)),
                RenderingPlan::Apply(
                    RenderingWorkaround::DisableDmabuf,
                    NVIDIA_APPIMAGE_GLES_REASON
                ),
                "{setting:?}"
            );
            assert_eq!(
                plan_with_setting(vars, WEBKIT_2_54, false, false, gpu(setting, false)),
                RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, APPIMAGE_GLES_REASON),
                "{setting:?}"
            );
        }
    }

    #[test]
    fn operator_variables_outrank_the_setting_and_are_named() {
        let overrides: &[(&str, &str)] = &[
            (DISABLE_DMABUF, "0"),
            (DISABLE_DMABUF, "1"),
            (FORCE_SHARED_MEMORY, "1"),
            (DISABLE_COMPOSITING, "0"),
            (DISABLE_COMPOSITING, "1"),
            (DISABLE_COMPOSITING_SETTING, "1"),
            (DISABLE_COMPOSITING_SETTING, "0"),
            (FORCE_DMABUF, "1"),
        ];
        for &(name, value) in overrides {
            let vars = [(WAYLAND_DISPLAY, "wayland-0"), (name, value)];
            let expected = plan_on_host(&vars, WEBKIT_BUNDLED, true, true);
            // A recorded crash does count for FORCE_DMABUF on Wayland.
            let flag = name != FORCE_DMABUF;
            for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
                assert_eq!(
                    plan_with_setting(&vars, WEBKIT_BUNDLED, true, true, gpu(setting, flag)),
                    expected,
                    "{name}={value} {setting:?}"
                );
            }
            let env = |key: &str| {
                vars.iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| OsString::from(v))
            };
            assert_eq!(env_override(&env), Some(name), "{name}={value}");
        }
    }

    #[test]
    fn variables_this_app_claimed_are_not_overrides() {
        for (name, claimed) in [
            (DISABLE_DMABUF, DISABLE_DMABUF.to_string()),
            (FORCE_DMABUF, FORCE_DMABUF.to_string()),
            (
                DISABLE_COMPOSITING,
                [FORCE_SHARED_MEMORY, FORCE_DMABUF, DISABLE_COMPOSITING].join(","),
            ),
        ] {
            let vars = [
                (WAYLAND_DISPLAY, "wayland-0"),
                (name, "1"),
                (APPLIED_WORKAROUND, claimed.as_str()),
            ];
            let env = |key: &str| {
                vars.iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| OsString::from(v))
            };
            assert_eq!(env_override(&env), None, "{name}");
            assert_eq!(
                plan_with_setting(&vars, WEBKIT_2_54, true, true, GpuInputs::default()),
                RenderingPlan::Gpu {
                    force_dmabuf: false,
                    reason: NVIDIA_WAYLAND_GPU_REASON
                },
                "{name}"
            );
        }
    }

    #[test]
    fn setting_decisions_are_a_fixed_point_across_a_relaunch() {
        for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
            for nvidia in [true, false] {
                for host in [WAYLAND_HOST, X11_HOST, APPIMAGE_WAYLAND_HOST] {
                    let inputs = gpu(setting, false);
                    let first = plan_with_setting(host, WEBKIT_2_54, true, nvidia, inputs);
                    let mut relaunch: Vec<(&str, &str)> = host.to_vec();
                    let claimed = match &first {
                        RenderingPlan::Apply(workaround, _) => workaround.variables().join(","),
                        RenderingPlan::Gpu {
                            force_dmabuf: true, ..
                        } => FORCE_DMABUF.to_string(),
                        _ => String::new(),
                    };
                    for name in claimed.split(',').filter(|name| !name.is_empty()) {
                        relaunch.push((name, "1"));
                    }
                    if !claimed.is_empty() {
                        relaunch.push((APPLIED_WORKAROUND, claimed.as_str()));
                    }
                    assert_eq!(
                        plan_with_setting(&relaunch, WEBKIT_2_54, true, nvidia, inputs),
                        first,
                        "{setting:?} nvidia={nvidia} {host:?}"
                    );
                }
            }
        }
    }

    fn env_after(vars: &[(&str, &str)], plan: &RenderingPlan) -> Vec<(String, String)> {
        let claimed = vars
            .iter()
            .find(|(key, _)| *key == APPLIED_WORKAROUND)
            .map(|(_, value)| value.split(',').collect::<Vec<_>>())
            .unwrap_or_default();
        let mut env: Vec<(String, String)> = vars
            .iter()
            .filter(|(key, _)| *key != APPLIED_WORKAROUND && !claimed.contains(key))
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        let set: &[&str] = match plan {
            RenderingPlan::Apply(workaround, _) => workaround.variables(),
            RenderingPlan::Gpu {
                force_dmabuf: true, ..
            } => &[FORCE_DMABUF],
            _ => &[],
        };
        for name in set {
            env.retain(|(key, _)| key != name);
            env.push((name.to_string(), "1".to_string()));
        }
        env
    }

    fn cpu_painting_on(
        vars: &[(&str, &str)],
        webkit_version: (u32, u32, u32),
        nvidia: bool,
        inputs: GpuInputs,
    ) -> bool {
        let plan = plan_with_setting(vars, webkit_version, true, nvidia, inputs);
        let env = env_after(vars, &plan);
        paints_on_cpu(
            |name| {
                env.iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            webkit_version,
            inputs,
            || true,
        )
    }

    #[test]
    fn the_legacy_compositor_is_every_webkitgtk_before_2_54_whatever_paints() {
        // 2.54 forced onto the CPU still composites with Skia, so cpu_painting is not the test.
        assert!(legacy_compositor((2, 52, 6)));
        assert!(legacy_compositor((2, 53, 92)));
        assert!(!legacy_compositor((2, 54, 0)));
        assert!(!legacy_compositor((2, 54, 2)));
        assert!(!legacy_compositor((3, 0, 0)));
    }

    #[test]
    fn cpu_painting_is_false_only_with_skia_on_the_gpu_path_kept() {
        let hosts = [
            ("wayland", WAYLAND_HOST),
            ("x11", X11_HOST),
            ("appimage-wayland", APPIMAGE_WAYLAND_HOST),
        ];
        let versions = [
            MODERN_WEBKIT,
            (2, 45, 90),
            (2, 46, 0),
            WEBKIT_BUNDLED,
            (2, 52, 3),
            WEBKIT_2_53,
            WEBKIT_2_54,
        ];
        for version in versions {
            for (name, vars) in hosts {
                for nvidia in [false, true] {
                    for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
                        for flag in [false, true] {
                            // Cairo, before 2.46, rasterizes on the CPU whatever composites.
                            let cairo = version < (2, 46, 0);
                            let expected = if cairo || flag || setting == GpuRendering::Off {
                                true
                            } else {
                                match (setting, nvidia, name) {
                                    // These helpers model driver 580, where On keeps the X11 compositing fallback.
                                    (GpuRendering::On, true, "x11") => true,
                                    (GpuRendering::Auto, true, "x11") => true,
                                    (GpuRendering::Auto, false, "appimage-wayland") => true,
                                    (GpuRendering::Auto, true, _) => {
                                        version < WAYLAND_GPU_MIN_VERSION
                                    }
                                    _ => false,
                                }
                            };
                            assert_eq!(
                                cpu_painting_on(vars, version, nvidia, gpu(setting, flag)),
                                expected,
                                "{version:?} {name} nvidia={nvidia} {setting:?} flag={flag}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_shadows_follow_the_nvidia_x11_driver_gate() {
        for version in [
            WEBKIT_BUNDLED,
            (2, 52, 6),
            (2, 54, 0),
            (2, 54, 1),
            WEBKIT_2_54,
        ] {
            for branch in [0, 580, 589, 590, 595, 615] {
                for setting in [GpuRendering::Auto, GpuRendering::On, GpuRendering::Off] {
                    let inputs = gpu(setting, false);
                    let plan =
                        plan_with_setting_on_branch(X11_HOST, version, true, Some(branch), inputs);
                    let env = env_after(X11_HOST, &plan);
                    let cpu_painting = paints_on_cpu(
                        |name| {
                            env.iter()
                                .find(|(key, _)| key == name)
                                .map(|(_, value)| OsString::from(value))
                        },
                        version,
                        inputs,
                        || true,
                    );
                    assert_eq!(
                        cpu_painting,
                        branch < 590 || setting == GpuRendering::Off,
                        "WebKit {version:?}, NVIDIA {branch}, {setting:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_painting_follows_an_operators_variables() {
        let auto = GpuInputs::default();
        let on_wayland = |extra: &[(&'static str, &'static str)]| {
            let mut vars = WAYLAND_HOST.to_vec();
            vars.extend_from_slice(extra);
            vars
        };
        for (extra, nvidia, expected) in [
            (vec![(DISABLE_DMABUF, "1")], false, true),
            (vec![(DISABLE_DMABUF, "")], false, true),
            (vec![(DISABLE_DMABUF, "0")], false, false),
            (vec![(DISABLE_COMPOSITING, "1")], false, true),
            (vec![(DISABLE_COMPOSITING, "")], false, false),
            (vec![(DISABLE_COMPOSITING, "0")], false, false),
            // SHM is still GPU painting from 2.54.
            (vec![(FORCE_SHARED_MEMORY, "1")], false, false),
            (vec![(SKIA_CPU_RENDERING, "1")], false, true),
            (vec![(SKIA_CPU_RENDERING, "0")], false, false),
            (vec![(FORCE_DMABUF, "1")], true, false),
            (vec![(FORCE_DMABUF, "0")], true, false),
            (vec![], true, false),
        ] {
            assert_eq!(
                cpu_painting_on(&on_wayland(&extra), WEBKIT_2_54, nvidia, auto),
                expected,
                "{extra:?} nvidia={nvidia}"
            );
        }
        assert!(cpu_painting_on(
            &on_wayland(&[(FORCE_DMABUF, "1")]),
            WEBKIT_2_54,
            true,
            gpu(GpuRendering::Auto, true)
        ));
        let relaunch = on_wayland(&[(DISABLE_DMABUF, "1"), (APPLIED_WORKAROUND, DISABLE_DMABUF)]);
        assert!(!cpu_painting_on(&relaunch, WEBKIT_2_54, false, auto));
    }

    #[test]
    fn below_2_54_the_gpu_look_needs_hardware_gl_evidence() {
        let env = |_: &str| None;
        for (version, without_evidence) in [
            (WEBKIT_BUNDLED, true),
            ((2, 52, 6), true),
            (WEBKIT_2_53, true),
            ((2, 54, 0), false),
            (WEBKIT_2_54, false),
        ] {
            assert!(!paints_on_cpu(env, version, GpuInputs::default(), || true));
            assert_eq!(
                paints_on_cpu(env, version, GpuInputs::default(), || false),
                without_evidence,
                "{version:?}"
            );
        }
    }

    #[test]
    fn the_hardware_check_runs_only_when_it_decides() {
        let unused = || -> bool { panic!("hardware_gl ran without deciding anything") };
        let none = |_: &str| None;
        let skia_cpu = |name: &str| (name == SKIA_CPU_RENDERING).then(|| OsString::from("1"));
        let off = gpu(GpuRendering::Off, false);
        assert!(paints_on_cpu(none, WEBKIT_BUNDLED, off, unused));
        assert!(paints_on_cpu(
            none,
            WEBKIT_BUNDLED,
            gpu(GpuRendering::Auto, true),
            unused
        ));
        assert!(paints_on_cpu(
            none,
            MODERN_WEBKIT,
            GpuInputs::default(),
            unused
        ));
        assert!(paints_on_cpu(
            skia_cpu,
            WEBKIT_BUNDLED,
            GpuInputs::default(),
            unused
        ));
        assert!(!paints_on_cpu(
            none,
            WEBKIT_2_54,
            GpuInputs::default(),
            unused
        ));
    }

    #[test]
    fn hardware_gl_needs_a_loadable_vendor_with_its_devices() {
        let root = tempfile::tempdir().unwrap();
        let path = |rel: &str| root.path().join(rel);
        let (dev, class, vendors) = (path("dev"), path("class"), path("vendors"));
        for dir in [&dev.join("dri"), &class, &vendors] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let touch = |rel: &str| std::fs::write(dev.join(rel), "").unwrap();
        let remove = |rel: &str| std::fs::remove_file(dev.join(rel)).unwrap();
        let node = |name: &str, driver: &str| {
            let device = class.join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            let target = format!("../../../bus/pci/drivers/{driver}");
            std::os::unix::fs::symlink(target, device.join("driver")).unwrap();
        };
        let vendor = |file: &str, library: &str| {
            let json = format!(
                r#"{{"file_format_version": "1.0.0", "ICD": {{"library_path": "{library}"}}}}"#
            );
            std::fs::write(vendors.join(file), json).unwrap();
        };
        let available = || hardware_gl_available(|_| None, &dev, &class, &[&vendors]);

        // NVIDIA needs nvidiactl, an nvidiaN and its vendor, but no render node.
        vendor("10_nvidia.json", "libEGL_nvidia.so.0");
        node("renderD128", "nvidia");
        touch("dri/renderD128");
        assert!(!available(), "a render node alone: llvmpipe");
        touch("nvidia1");
        assert!(!available(), "nvidiaN without nvidiactl: llvmpipe");
        touch("nvidiactl");
        assert!(available());
        remove("dri/renderD128");
        assert!(available(), "NVIDIA's EGL renders with /dev/dri hidden");
        remove("nvidia1");
        touch("nvidia-modeset");
        assert!(!available(), "nvidia-modeset is not a GPU");
        touch("nvidia0");
        assert!(available());
        for name in GL_SELECTION_OVERRIDES {
            let env = |key: &str| (key == *name).then(|| OsString::from("1"));
            assert!(
                !hardware_gl_available(env, &dev, &class, &[&vendors]),
                "{name}"
            );
        }
        // Without NVIDIA's vendor, glvnd falls back to Mesa's llvmpipe.
        std::fs::remove_file(vendors.join("10_nvidia.json")).unwrap();
        vendor("50_mesa.json", "libEGL_mesa.so.0");
        assert!(!available());

        node("card0", "i915");
        touch("dri/card0");
        assert!(!available(), "a primary node is not a render node");
        node("renderD129", "virtio_gpu");
        touch("dri/renderD129");
        assert!(
            !available(),
            "a virtual GPU may be llvmpipe behind its render node"
        );
        node("renderD130", "amdgpu");
        assert!(!available(), "/dev/dri lacks the node");
        touch("dri/renderD130");
        assert!(available());
        std::fs::remove_file(vendors.join("50_mesa.json")).unwrap();
        std::fs::write(vendors.join("broken.json"), "{").unwrap();
        assert!(!available(), "Mesa's GPU without Mesa's vendor");
        vendor("50_mesa.json", "/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0");
        assert!(available());
    }

    #[test]
    fn only_a_gpu_path_on_wayland_asks_for_supervision() {
        let decision = |gpu_path: Option<&'static str>, wayland_session: bool| RendererDecision {
            applied: None,
            gpu_path,
            env_override: None,
            webkit_version: WEBKIT_2_54,
            wayland_session,
            shared_memory_host: false,
            nvidia_driver_branch: None,
            hardware_gl: None,
            cpu_painting: false,
        };
        assert!(decision(Some(GPU_ON_REASON), true).wants_supervision());
        assert!(!decision(Some(GPU_ON_REASON), false).wants_supervision());
        assert!(!decision(None, true).wants_supervision());
        for (reason, supervised) in [
            (NVIDIA_WAYLAND_SHM_REASON, true),
            (NVIDIA_WAYLAND_REASON, false),
        ] {
            let applied = RendererDecision {
                applied: Some((&[FORCE_SHARED_MEMORY], reason)),
                ..decision(None, true)
            };
            assert_eq!(applied.wants_supervision(), supervised, "{reason}");
        }
    }

    const HOST_MODE: (&str, &str) = (crate::appimage_webkit::MODE_ENV, "host");

    #[test]
    fn a_host_mode_appimage_on_wayland_gets_the_native_plan() {
        let vars = [
            (WAYLAND_DISPLAY, "wayland-0"),
            (APPIMAGE, "/tmp/Unsloth.AppImage"),
            HOST_MODE,
        ];
        assert_eq!(
            plan(&vars),
            RenderingPlan::Apply(RenderingWorkaround::ForceSharedMemory, WAYLAND_REASON)
        );
        assert_eq!(
            plan(&vars[..2]),
            RenderingPlan::Apply(RenderingWorkaround::DisableDmabuf, WAYLAND_REASON)
        );
    }

    #[test]
    fn a_host_mode_appimage_on_nvidia_x11_reports_the_native_reason() {
        assert_eq!(
            plan_on_nvidia(&[
                (APPIMAGE, "/tmp/Unsloth.AppImage"),
                HOST_MODE,
                (GDK_BACKEND, "x11")
            ]),
            RenderingPlan::Apply(
                RenderingWorkaround::DisableCompositingOnNvidiaX11,
                NVIDIA_REASON
            )
        );
    }

    #[test]
    fn a_host_mode_appimage_is_not_held_to_the_bundled_gles_check() {
        assert_eq!(
            plan_with_version_and_gles(
                &[(APPIMAGE, "/tmp/Unsloth.AppImage"), HOST_MODE],
                MODERN_WEBKIT,
                false
            ),
            RenderingPlan::PreserveEnvironment
        );
    }

    #[test]
    fn smooth_scrolling_is_off_only_without_compositing() {
        let off = |value: &str| Some(OsString::from(value));
        assert!(smooth_scrolling_with(false, None));
        assert!(smooth_scrolling_with(false, off("0").as_deref()));
        assert!(smooth_scrolling_with(false, off("").as_deref()));
        assert!(!smooth_scrolling_with(true, None));
        for value in ["1", "00", "false"] {
            assert!(
                !smooth_scrolling_with(false, off(value).as_deref()),
                "{value}"
            );
        }
    }

    #[test]
    fn the_memory_pressure_monitor_is_off_only_on_the_affected_webkit() {
        for (version, expected) in [
            (WEBKIT_BUNDLED, MemoryPressureMonitor::WebKitDefault),
            ((2, 52, 3), MemoryPressureMonitor::WebKitDefault),
            (WEBKIT_2_53, MemoryPressureMonitor::WebKitDefault),
            ((2, 54, 0), MemoryPressureMonitor::Disabled),
            (WEBKIT_2_54, MemoryPressureMonitor::Disabled),
            ((2, 54, 4), MemoryPressureMonitor::Disabled),
            ((2, 55, 0), MemoryPressureMonitor::Disabled),
            ((2, 55, 1), MemoryPressureMonitor::WebKitDefault),
            ((2, 56, 0), MemoryPressureMonitor::WebKitDefault),
        ] {
            assert_eq!(
                memory_pressure_monitor_plan(false, version),
                expected,
                "{version:?}"
            );
        }
    }

    #[test]
    fn an_operators_memory_pressure_value_stands_on_every_webkit() {
        for version in [WEBKIT_BUNDLED, WEBKIT_2_54, (2, 56, 0)] {
            assert_eq!(
                memory_pressure_monitor_plan(true, version),
                MemoryPressureMonitor::Operator,
                "{version:?}"
            );
        }
    }
}
