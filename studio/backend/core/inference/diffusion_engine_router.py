# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One engine per load: diffusers on CUDA/ROCm/XPU, native sd.cpp on CPU or MPS when enabled; MLX
auto takes plain text-to-image on Apple Silicon, else diffusers MPS; explicit picks refused,
never swapped; env override wins over a per-load pick."""

from __future__ import annotations

import functools
import importlib.util
import os
import re
import platform
import sys
import threading
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Optional

from core.inference.diffusion_device import diffusion_target_is_cpu, resolve_diffusion_device_target
from core.inference.diffusion_families import (
    DiffusionFamily,
    family_mlx_supported,
    family_pipeline_available,
    family_sd_cpp_supported,
    modular_image_family_names,
    pipeline_available_family_names,
    pipeline_device_refused,
)
from core.inference.sd_cpp_backend import (
    _card_lookup_inventory,
    _hardware_inventory_generation,
    _install_allowed,
    _managed_tree_in_use,
    _accelerator_changed,
    _pin_moved,
    _server_binary_runnable,
    NATIVE_FAILURE_DLL,
    NATIVE_FAILURE_INSTALL,
    NATIVE_FAILURE_EXEC,
    clear_native_start_failure,
    cuda_build_lacks_card,
    ensure_sd_cpp_binary,
    last_native_start_failure,
    native_host_label,
    native_package_missing,
    note_native_start_failure,
    ensure_sd_server_binary,
    image_family_install_accelerator,
    note_unlaunchable_accelerator_build,
    off_torch_build_mismatch,
    preferred_accelerator,
    sd_cpp_binary_runs_family,
    sd_cpp_vulkan_fallback_enabled,
    usable_or_recorded_failure,
)
from core.inference.sd_cpp_engine import (
    ENGINE_DIFFUSERS,
    ENGINE_MLX,
    ENGINE_SD_CPP,
    SdCppEngine,
    select_diffusion_engine,
)
from loggers import get_logger

logger = get_logger(__name__)

_DISABLE_TOKENS = frozenset({"0", "off", "false", "no"})
_ENABLE_TOKENS = frozenset({"1", "on", "true", "yes"})

# Without this map the installer defaults to "cpu" for force-native GPU loads.
_INSTALL_ACCELERATOR = {"rocm": "rocm", "cuda": "cuda", "xpu": "vulkan"}


def _install_accelerator_for(backend: str) -> str:
    return _INSTALL_ACCELERATOR.get(backend, "auto")


_OFF_TORCH_VENDOR_ACCELERATOR = {"nvidia": "cuda"}
_off_torch_warned: set[str] = set()


@dataclass(frozen = True)
class OffTorchDevice:
    """index is nvidia-smi's row, never a torch ordinal."""

    vendor: str
    index: int
    accelerator: str

    @property
    def label(self) -> str:
        return f"{self.vendor}:{self.index}"

    def child_env(self) -> dict[str, str]:
        # nvidia-smi numbers cards in PCI order; CUDA's default is fastest-first.
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.index)}


def _warn_off_torch_once(raw: str, message: str, *args: Any) -> None:
    if raw in _off_torch_warned:
        return
    _off_torch_warned.add(raw)
    logger.warning(message, *args)


def _physical_inventory() -> dict:
    return _card_lookup_inventory() or {}


def off_torch_sd_cpp_device(backend: Optional[str] = None) -> Optional[OffTorchDevice]:
    """Card for native image generation that torch cannot drive; None keeps the default routing."""
    raw = os.environ.get("UNSLOTH_DIFFUSION_SD_CPP_DEVICE", "").strip().lower()
    if not raw:
        return None
    vendor, _, index_text = raw.partition(":")
    vendor = vendor.strip()
    accelerator = _OFF_TORCH_VENDOR_ACCELERATOR.get(vendor)
    try:
        index = int(index_text) if index_text.strip() else 0
    except ValueError:
        index = -1
    if accelerator is None or index < 0:
        _warn_off_torch_once(
            raw,
            "UNSLOTH_DIFFUSION_SD_CPP_DEVICE=%r is not understood (expected nvidia or "
            "nvidia:<index>); ignoring it",
            raw,
        )
        return None
    if backend is None:
        backend = resolve_diffusion_device_target().backend
    if _INSTALL_ACCELERATOR.get(backend) == accelerator:
        return None
    inventory = _physical_inventory()
    unanswered = set(inventory.get("unanswered") or ())
    # Per vendor: an unanswered AMD probe says nothing about NVIDIA.
    if vendor not in unanswered and not (inventory.get("unknown") and not unanswered):
        present = any(
            isinstance(device, dict)
            and device.get("vendor") == vendor
            and device.get("index") == index
            for device in inventory.get("devices") or ()
        )
        if not present:
            _warn_off_torch_once(
                raw,
                "UNSLOTH_DIFFUSION_SD_CPP_DEVICE=%s: this host lists no such card; ignoring it",
                raw,
            )
            return None
    if cuda_build_lacks_card(accelerator):
        _warn_off_torch_once(
            raw,
            "UNSLOTH_DIFFUSION_SD_CPP_DEVICE=%s: the CUDA stable-diffusion.cpp build does not run on "
            "this graphics card or its driver; ignoring it",
            raw,
        )
        return None
    return OffTorchDevice(vendor = vendor, index = index, accelerator = accelerator)


_VULKAN_SD_CPP_PLATFORMS = frozenset({("linux", "x86_64"), ("win32", "amd64")})


@functools.lru_cache(maxsize = 1)
def _vulkan_loader_loads() -> bool:
    import ctypes
    try:
        if sys.platform == "win32":
            ctypes.WinDLL("vulkan-1.dll")
        else:
            ctypes.CDLL("libvulkan.so.1")
        return True
    except Exception:  # noqa: BLE001
        return False


def _masked_vendors() -> set:
    """Vendors with a set mask (all if unreadable); Vulkan ignores masks, so keep their hidden cards hidden."""
    try:
        from utils.hardware.hardware import _VISIBILITY_MASK_VENDORS, _ze_affinity_mask

        masked = set()
        for var, vendors in _VISIBILITY_MASK_VENDORS.items():
            value = _ze_affinity_mask() if var == "ZE_AFFINITY_MASK" else os.environ.get(var)
            if value is not None:
                masked |= vendors
        return masked
    except Exception:  # noqa: BLE001
        return {"amd", "intel", "nvidia"}


_RENDER_NODE_VENDORS = {"0x1002": "amd", "0x8086": "intel"}


def _accessible_render_vendors(vendors) -> set:
    import glob

    found = set()
    for node in glob.glob("/dev/dri/renderD*"):
        accessible = os.access(node, os.R_OK | os.W_OK)
        try:
            with open(
                f"/sys/class/drm/{os.path.basename(node)}/device/vendor", encoding = "utf-8"
            ) as f:
                pci_vendor = f.read().strip().lower()
        except OSError:
            # An openable node of unknown vendor could be sd.cpp's first pick.
            if accessible:
                return set()
            continue
        vendor = _RENDER_NODE_VENDORS.get(pci_vendor)
        if vendor is None:
            if accessible:
                return set()
            continue
        if vendor in vendors and accessible:
            found.add(vendor)
    return found


def _reachable_intel_arc_render_node() -> bool:
    import glob

    from utils.hardware.hardware import _intel_pci_device_is_xpu_class

    for node in glob.glob("/dev/dri/renderD*"):
        if not os.access(node, os.R_OK | os.W_OK):
            continue
        device = f"/sys/class/drm/{os.path.basename(node)}/device"
        try:
            with open(f"{device}/vendor", encoding = "utf-8") as f:
                if _RENDER_NODE_VENDORS.get(f.read().strip().lower()) != "intel":
                    continue
        except OSError:
            continue
        try:
            if _intel_pci_device_is_xpu_class(device) is True:
                return True
        except Exception:  # noqa: BLE001 -- unknown class: not proof the Arc is reachable
            continue
    return False


def _vulkan_mask_selects() -> bool:
    """ggml reads this mask itself; anything but a list of ordinals selects nothing or throws."""
    mask = os.environ.get("GGML_VK_VISIBLE_DEVICES")
    return mask is None or bool(re.fullmatch(r"\s*\d+(?:[\s,]+\d+)*[\s,]*", mask))


_LLAMA_VULKAN_PROBE_TTL_S = 30.0
_LLAMA_VULKAN_PROBE_CACHE: dict[
    str, tuple[tuple[Any, ...], float, tuple[tuple[str, bool, bool], ...]]
] = {}
_LLAMA_VULKAN_PROBE_LOCK = threading.Lock()
_LLAMA_VULKAN_ENV_VARS: tuple[str, ...] = (
    "GGML_VK_VISIBLE_DEVICES",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_ADD_DRIVER_FILES",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "MESA_VK_DEVICE_SELECT",
    "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE",
    "DRI_PRIME",
)
_SYNTHETIC_VULKAN_NAME_RE = re.compile(r"\s*Vulkan\d+\s*", re.IGNORECASE)


def _path_stat_stamp(path: str) -> Optional[tuple[int, int, int, int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        getattr(st, "st_ctime_ns", 0),
    )


def _vulkan_lib_stamps(
    lib_dir: Any,
) -> tuple[tuple[str, Optional[tuple[int, int, int, int, int]]], ...]:
    stem = "ggml-vulkan.dll" if sys.platform == "win32" else "libggml-vulkan.so"
    try:
        entries = sorted(
            (entry.name, entry.path)
            for entry in os.scandir(lib_dir)
            if (entry.name == stem or entry.name.startswith(stem + ".")) and entry.is_file()
        )
    except OSError:
        return ()
    return tuple((name, _path_stat_stamp(path)) for name, path in entries)


def _llama_server_binary_path() -> Optional[str]:
    try:
        from core.inference.sd_cpp_engine import _llama_server_binary
        return _llama_server_binary()
    except Exception:  # noqa: BLE001 -- unavailable llama.cpp probe keeps CPU routing
        return None


def _llama_install_marker(binary: Optional[str] = None) -> Optional[dict]:
    try:
        from utils.llama_cpp_freshness import read_install_marker

        target = _llama_server_binary_path() if binary is None else binary
        if not target:
            return None
        marker = read_install_marker(target)
        return marker if isinstance(marker, dict) else None
    except Exception:  # noqa: BLE001 -- unreadable marker falls back to default routing
        return None


def _configured_llama_backend(binary: Optional[str] = None) -> Optional[str]:
    from utils.prebuilt.llama_backend import (
        environment_backend_override,
        marker_backend,
        marker_backend_request,
    )

    override = environment_backend_override(
        os.environ.get("UNSLOTH_LLAMA_CPP_BACKEND"), os.environ.get("UNSLOTH_FORCE_VULKAN")
    )
    if override is not None:
        return override
    marker = _llama_install_marker(binary)
    if not marker:
        return None
    request = marker_backend_request(marker)
    effective = marker_backend(marker)
    if marker.get("backend_request_unsatisfied"):
        # Unsatisfied requests never opt in; fallback Vulkan stays eligible via "auto".
        if request == "vulkan":
            return None if effective == "vulkan" else (effective or "cpu")
        return "auto" if effective == "vulkan" else request
    if request == "vulkan" and effective is not None and effective != "vulkan":
        return effective
    return request


def _vulkan_backend_requested() -> bool:
    return _configured_llama_backend() == "vulkan"


def _llama_vulkan_probe_identity(
    binary: str, lib_dir: Any, resolved: Any
) -> Optional[tuple[Any, ...]]:
    binary_stamp = _path_stat_stamp(binary)
    if binary_stamp is None:
        return None
    resolved_stamp = binary_stamp if str(resolved) == binary else _path_stat_stamp(str(resolved))
    return (
        binary_stamp,
        resolved_stamp,
        _path_stat_stamp(str(lib_dir)),
        _vulkan_lib_stamps(lib_dir),
        tuple(os.environ.get(var) for var in _LLAMA_VULKAN_ENV_VARS),
        _hardware_inventory_generation(),
    )


def _llama_vulkan_devices(binary: str) -> tuple[tuple[str, bool, bool], ...]:
    try:
        from core.inference.llama_cpp import (
            LlamaCppBackend,
            _lib_dir_has_ggml_backend,
            _load_probe_memo_armed,
            _resolve_llama_binary,
        )

        resolved = _resolve_llama_binary(binary)
        lib_dir = resolved.parent
        memo_armed = _load_probe_memo_armed()
    except Exception:  # noqa: BLE001 -- unavailable llama.cpp probe keeps CPU routing
        return ()
    identity = None if memo_armed else _llama_vulkan_probe_identity(binary, lib_dir, resolved)
    if identity is not None:
        with _LLAMA_VULKAN_PROBE_LOCK:
            cached = _LLAMA_VULKAN_PROBE_CACHE.get(binary)
            if cached is not None and cached[0] == identity:
                if time.monotonic() - cached[1] < _LLAMA_VULKAN_PROBE_TTL_S:
                    return cached[2]
    try:
        # Use raw probe directly to avoid writing/reading UI-only _vulkan_inventory_cache or mutating rows.
        rows = LlamaCppBackend._run_vulkan_probe(binary) or ()
    except Exception:  # noqa: BLE001 -- failed probe must not be cached or break routing
        return ()
    result = tuple(
        (str(row.get("name") or ""), bool(row.get("is_igpu")), row.get("type_known") is True)
        for row in rows
        if isinstance(row, dict)
    )
    # Empty rows from a Vulkan-capable bundle may be a timeout/crash; cache only CPU-only or non-empty.
    should_cache = identity is not None and (
        bool(result) or not _lib_dir_has_ggml_backend(lib_dir, "vulkan")
    )
    if should_cache:
        with _LLAMA_VULKAN_PROBE_LOCK:
            _LLAMA_VULKAN_PROBE_CACHE[binary] = (identity, time.monotonic(), result)
    return result


def _llama_vulkan_hardware_gpu(binary: Optional[str], *, allow_igpu: bool) -> bool:
    if not binary:
        return False
    try:
        from core.inference.llama_cpp import _SOFTWARE_GPU_NAME_RE
    except Exception:  # noqa: BLE001 -- unavailable llama.cpp probe keeps CPU routing
        return False
    return any(
        name.strip()
        and not _SYNTHETIC_VULKAN_NAME_RE.fullmatch(name)
        and not _SOFTWARE_GPU_NAME_RE.search(name)
        and (allow_igpu or (type_known and not is_igpu))
        for name, is_igpu, type_known in _llama_vulkan_devices(binary)
    )


def _vulkan_gpu_for_cpu_torch() -> bool:
    if not sd_cpp_vulkan_fallback_enabled():
        return False
    if (sys.platform, platform.machine().lower()) not in _VULKAN_SD_CPP_PLATFORMS:
        return False
    if not _vulkan_mask_selects():
        return False
    # Its ordinals index the raw Vulkan list, so it never vouches for which card a mixed host gets.
    vk_mask = os.environ.get("GGML_VK_VISIBLE_DEVICES")
    inventory = _physical_inventory()
    if inventory.get("unknown") or "nvidia" in (inventory.get("unanswered") or ()):
        return False
    devices = [d for d in inventory.get("devices") or () if isinstance(d, dict)]
    if any(d.get("vendor") == "nvidia" for d in devices) or _nvidia_adapter_present():
        return False

    gpus = [d for d in devices if d.get("vendor") in ("amd", "intel")]
    masked = _masked_vendors()
    if not gpus:
        # Virtualized GPUs (e.g. virtio-gpu/Venus) are absent from AMD/Intel sysfs inventory.
        if masked:
            return False
        binary = _llama_server_binary_path()
        configured_backend = _configured_llama_backend(binary = binary)
        if configured_backend not in (None, "auto", "vulkan"):
            return False
        return _vulkan_loader_loads() and _llama_vulkan_hardware_gpu(
            binary, allow_igpu = configured_backend == "vulkan"
        )
    if sys.platform != "win32":
        reachable = _accessible_render_vendors({d.get("vendor") for d in gpus})
        gpus = [d for d in gpus if d.get("vendor") in reachable]
    if not gpus or any(d.get("vendor") in masked for d in gpus):
        return False

    # A non-Arc iGPU can render slower than the CPU build, so Vulkan must be requested.
    vulkan_requested: Optional[bool] = None

    def _renders(device: dict) -> bool:
        nonlocal vulkan_requested
        if device.get("vendor") == "amd":
            return True
        if device.get("vendor") != "intel":
            return False
        if "xpu_class" in device:
            if device.get("xpu_class") is True:
                return True
        elif "arc" in str(device.get("name") or "").lower().replace("(tm)", " ").split():
            return True
        if vulkan_requested is None:
            vulkan_requested = _vulkan_backend_requested()
        return vulkan_requested

    rendering = [d for d in gpus if _renders(d)]
    if len(rendering) < len(gpus):
        # Unpinned sd.cpp takes a discrete GPU before an iGPU, but mask ordinals may name the iGPU.
        if vk_mask is not None or not rendering:
            return False
        if any(d.get("vendor") != "intel" for d in gpus if not _renders(d)):
            return False
        # The vendor-level node check cannot tell an Arc's node from the iGPU's.
        if sys.platform != "win32" and not _reachable_intel_arc_render_node():
            rendering = [d for d in rendering if d.get("vendor") != "intel"]
            if not rendering:
                return False
    # Beside an AMD card, an Intel-only ICD drives just the iGPU.
    rendering_vendors = {d.get("vendor") for d in rendering}
    return _hardware_vulkan_driver(rendering_vendors) and _vulkan_loader_loads()


_VENDOR_ICD_NEEDLES = {
    "amd": ("radeon", "radv", "amd"),
    "intel": ("intel",),
    "nvidia": ("nv-vk", "nvidia"),
}


def _hardware_vulkan_driver(vendors) -> bool:
    """On Windows an empty manifest walk is no evidence that no driver exists."""
    try:
        from utils.hardware.amd import _loadable_icd_manifests, _vulkan_icd_manifest_paths

        if not _vulkan_icd_manifest_paths():
            filtered = os.environ.get("VK_LOADER_DRIVERS_SELECT") or os.environ.get(
                "VK_LOADER_DRIVERS_DISABLE"
            )
            return sys.platform == "win32" and not filtered
        needles = [n for vendor in vendors for n in _VENDOR_ICD_NEEDLES.get(vendor, ())]
        return any(
            any(needle in os.path.basename(str(path)).lower() for needle in needles)
            for path in _loadable_icd_manifests()
        )
    except Exception:  # noqa: BLE001
        return False


def nvidia_runs_vulkan_build() -> bool:
    """Whether our Vulkan sd.cpp build can draw on this PC's NVIDIA card."""
    if (sys.platform, platform.machine().lower()) not in _VULKAN_SD_CPP_PLATFORMS:
        return False
    if not _vulkan_mask_selects():
        return False
    if "nvidia" in _masked_vendors():
        cards = [
            d
            for d in _physical_inventory().get("devices") or ()
            if isinstance(d, dict) and d.get("vendor") == "nvidia"
        ]
        if len(cards) != 1:
            return False
    return _hardware_vulkan_driver({"nvidia"}) and _vulkan_loader_loads()


def _nvidia_adapter_present() -> bool:
    """Hidden NVIDIA cards still count as Vulkan devices; unanswerable counts as present."""
    if sys.platform == "win32":
        try:
            from utils.hardware.hardware import (
                _windows_amd_adapter_records_by_luid,
                _windows_live_adapter_names,
            )

            records = _windows_amd_adapter_records_by_luid(0x10DE, distinguish_failure = True)
            if records is None:
                return True
            if not records:
                return False
            # The registry outlives the hardware, so the live scan must agree.
            live = _windows_live_adapter_names()
            return live is None or any("nvidia" in name.lower() for name in live)
        except Exception:  # noqa: BLE001
            return True
    import glob

    for vendor_file in glob.glob("/sys/class/drm/card*/device/vendor"):
        try:
            with open(vendor_file, encoding = "utf-8") as f:
                if f.read().strip().lower() == "0x10de":
                    return True
        except OSError:
            continue
    return False


_CUDA_SD_CPP_PLATFORMS = frozenset({("linux", "x86_64"), ("win32", "amd64"), ("linux", "aarch64")})


def _cuda_gpu_for_cpu_torch() -> bool:
    if not sd_cpp_vulkan_fallback_enabled():
        return False
    if (sys.platform, platform.machine().lower()) not in _CUDA_SD_CPP_PLATFORMS:
        return False
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in ("", "-1"):
        return False
    inventory = _physical_inventory()
    if not any(
        isinstance(device, dict) and device.get("vendor") == "nvidia"
        for device in inventory.get("devices") or ()
    ):
        return False
    from core.inference.sd_cpp_engine import llama_cpp_cuda_major

    cuda_major = llama_cpp_cuda_major()
    arm64 = platform.machine().lower() == "aarch64"
    if not cuda_major:
        # An older card or driver runs llama.cpp's Vulkan build; preferred_accelerator then picks ours. None on arm64.
        return not arm64 and cuda_build_lacks_card("cuda")
    if arm64:
        # The arm64 build needs a newer CUDA and glibc than the others.
        try:
            from core.inference.sd_cpp_backend import _installer_module
            ships = _installer_module().pinned_release_ships(
                system = "Linux", machine = "aarch64", accelerator = "cuda", cuda_major = cuda_major
            )
        except Exception:  # noqa: BLE001
            ships = None
        return ships is True
    return True


def _windows_arm64_vulkan_gpu() -> bool:
    if not sd_cpp_vulkan_fallback_enabled():
        return False
    if (sys.platform, platform.machine().lower()) != ("win32", "arm64"):
        return False
    try:
        from core.inference.sd_cpp_backend import _installer_module
        ships = _installer_module().pinned_release_ships(
            system = "Windows", machine = "ARM64", accelerator = "vulkan"
        )
    except Exception:  # noqa: BLE001
        ships = None
    if ships is not True:
        return False
    if not _vulkan_mask_selects():
        return False
    inventory = _physical_inventory()
    if inventory.get("unknown") or "nvidia" in (inventory.get("unanswered") or ()):
        return False
    devices = [d for d in inventory.get("devices") or () if isinstance(d, dict)]
    vendors = {d.get("vendor") for d in devices if d.get("vendor") in ("nvidia", "amd", "intel")}
    if vendors & _masked_vendors():
        return False
    if "nvidia" not in vendors and not _vulkan_backend_requested():
        return False
    return _hardware_vulkan_driver(vendors) and _vulkan_loader_loads()


def image_install_accelerator(backend: str) -> str:
    off_torch = off_torch_sd_cpp_device(backend)
    if off_torch is not None:
        return off_torch.accelerator
    if backend == "cpu" and _vulkan_gpu_for_cpu_torch():
        return "vulkan"
    # No CUDA build exists for Windows arm64.
    if backend in ("cpu", "cuda") and _windows_arm64_vulkan_gpu():
        return "vulkan"
    if backend == "cpu" and _cuda_gpu_for_cpu_torch():
        return "cuda"
    return _install_accelerator_for(backend)


def native_engine_on_gpu_beside_cpu_torch(*, settled: bool = False) -> bool:
    """``settled``: the sd.cpp build is installed, so read its binaries."""
    from core.inference import sd_cpp_backend
    from core.inference.sd_cpp_args import metal_without_torch

    # The Mac build is recorded as "cpu" and runs on Metal.
    if metal_without_torch():
        return True
    if settled:
        return not sd_cpp_backend.sd_cpp_binaries_all_cpu()
    builds = ("vulkan", "cuda", "rocm")
    return (
        sd_cpp_backend.preferred_accelerator(image_install_accelerator("cpu"), None) in builds
        or sd_cpp_backend.managed_sd_cpp_accelerator() in builds
    )


def image_gguf_vulkan_only(backend: Optional[str]) -> bool:
    from core.inference.sd_cpp_backend import preferred_accelerator
    return (
        backend == "cpu" and preferred_accelerator(image_install_accelerator(backend)) == "vulkan"
    )


def h3_video_install_accelerator(backend: str) -> str:
    if image_gguf_vulkan_only(backend):
        return "vulkan"
    return _install_accelerator_for(backend)


def image_build_accelerator(
    backend: str,
    card: Optional[str] = None,
    fam: Optional[DiffusionFamily] = None,
) -> str:
    return image_family_install_accelerator(
        preferred_accelerator(image_install_accelerator(backend), card), fam, card
    )


# _active_engine_name and _fallback_reason are mutated only under _lock.
_lock = threading.Lock()
# Serializes a whole engine switch; _lock alone is released during the slow unload().
_transition_lock = threading.Lock()
_active_engine_name: str = ENGINE_DIFFUSERS
_fallback_reason: Optional[str] = None
# Runs under _transition_lock just before the active engine unloads; may raise to refuse the switch.
before_engine_switch: ContextVar[Optional[Callable[[], None]]] = ContextVar(
    "before_engine_switch", default = None
)
_mlx_fallback_reason: Optional[str] = None
_engine_pick: Optional[str] = None

_MLX_MIN_MACOS = (14, 0)


MLX_OFF = "off"
MLX_AUTO = "auto"
MLX_FORCE = "force"


def mlx_mode() -> str:
    raw = os.environ.get("UNSLOTH_DIFFUSION_MLX", "auto").strip().lower()
    if raw in ("", "auto"):
        return MLX_AUTO
    if raw in _ENABLE_TOKENS:
        return MLX_FORCE
    return MLX_OFF


def _mlx_host_refusal() -> Optional[str]:
    if sys.platform != "darwin":
        return "the MLX engine runs on macOS only"
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return "the MLX engine needs Apple Silicon"
    release = platform.mac_ver()[0]
    try:
        version = tuple(int(part) for part in release.split(".")[:2])
    except ValueError:
        version = ()
    if not version or version < _MLX_MIN_MACOS:
        return f"the MLX engine needs macOS 14 or newer (found {release or 'unknown'})"
    return None


# mflux goes in --no-deps, so install_python_stack.py installs these beside it.
_MLX_RUNTIME_REQUIREMENTS: tuple[str, ...] = (
    "mlx>=0.32.0,<0.34.0",
    "pillow>=12.3.0,<14",
    "piexif>=1.1.3,<2",
    "platformdirs>=4,<5",
    "toml>=0.10.2,<1",
)
# Pillow 13.0.0 breaks every mflux 0.22 import (PIL._typing).
_MFLUX_022_REQUIREMENT = "pillow>=12.3.0,<13"


def _installed_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version(name)
    except (PackageNotFoundError, ValueError):
        return None


def _mlx_runtime_refusal() -> Optional[str]:
    """find_spec and distribution metadata only: never import mlx / mflux here."""
    missing = [name for name in ("mlx", "mflux") if importlib.util.find_spec(name) is None]
    if missing:
        return f"{' and '.join(missing)} not installed"
    from core.inference.mlx_diffusion_convert import MFLUX_COMPATIBLE_VERSIONS, MFLUX_VERSION

    installed_mflux = _installed_version("mflux")
    if installed_mflux not in MFLUX_COMPATIBLE_VERSIONS:
        return f"the MLX engine needs mflux=={MFLUX_VERSION} (found {installed_mflux or 'none'})"
    try:
        from packaging.requirements import Requirement
        extra = (_MFLUX_022_REQUIREMENT,) if installed_mflux == "0.22.0" else ()
        for spec in (*extra, *_MLX_RUNTIME_REQUIREMENTS):
            requirement = Requirement(spec)
            installed = _installed_version(requirement.name)
            if installed is None or not requirement.specifier.contains(installed, prereleases = True):
                return f"the MLX engine needs {spec} (found {installed or 'none'})"
    except Exception as exc:  # noqa: BLE001 -- no packaging, or a version it cannot parse
        return f"could not verify the MLX runtime versions ({exc})"
    return None


def has_active_loras(loras: Any) -> bool:
    """Loaders drop weight-0 entries; an unreadable weight counts as active."""
    for entry in loras or ():
        weight = getattr(entry, "weight", None)
        if weight is None:
            try:
                _lid, weight = entry
            except (TypeError, ValueError):
                return True
        try:
            if float(weight) != 0:
                return True
        except (TypeError, ValueError):
            return True
    return False


def mlx_selection(
    fam: Optional[DiffusionFamily],
    *,
    model_kind: Optional[str],
    gguf_filename: Optional[str],
    backend: Optional[str] = None,
    engine: Optional[str] = None,
    with_loras: bool = False,
    load_blocker: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    mode = mlx_mode()
    if mode == MLX_OFF:
        return False, None
    if mode == MLX_AUTO and _mlx_host_refusal():
        return False, None
    forced = os.environ.get("UNSLOTH_DIFFUSION_ENGINE", "auto").strip().lower()
    if forced in (ENGINE_DIFFUSERS, ENGINE_SD_CPP):
        return False, f"UNSLOTH_DIFFUSION_ENGINE={forced} overrides UNSLOTH_DIFFUSION_MLX"
    if engine in (ENGINE_DIFFUSERS, ENGINE_SD_CPP):
        return False, f"the load asked for the {engine} engine"
    if mode == MLX_AUTO and _engine_config()[2]:
        return False, "UNSLOTH_DIFFUSION_SD_CPP_MPS=1 asks for the native engine on the Mac GPU"
    if model_kind and model_kind != "gguf":
        return False, f"the MLX engine loads GGUF picks only (got {model_kind})"
    if fam is None or not family_mlx_supported(fam):
        name = getattr(fam, "name", None) or "unknown"
        return False, f"family '{name}' has no MLX implementation"
    if with_loras:
        from core.inference.mlx_diffusion_routing import mlx_capabilities
        if not mlx_capabilities(fam.name).loras:
            return False, f"the MLX engine does not apply LoRA adapters to {fam.name} yet"
    from core.inference.mlx_diffusion_convert import quant_convertible

    convertible, why = quant_convertible(gguf_filename)
    if not convertible:
        return False, why or "GGUF quant not convertible to MLX"
    host = _mlx_host_refusal()
    if host:
        return False, host
    if backend is None:
        backend = resolve_diffusion_device_target().backend
    if backend not in ("mps", "cpu"):
        return False, f"device backend '{backend}' is not Apple MPS"
    runtime = _mlx_runtime_refusal()
    if runtime:
        return False, runtime
    if mode == MLX_AUTO and load_blocker:
        return False, f"{load_blocker} (diffusers serves this load)"
    return True, None


def mlx_load_blocker(
    *,
    component_files: Any = None,
    transformer_quant: Optional[str] = None,
    text_encoder_quant: Optional[str] = None,
) -> Optional[str]:
    from core.inference.mlx_diffusion_routing import load_blocker
    return load_blocker(
        component_files = component_files,
        transformer_quant = transformer_quant,
        text_encoder_quant = text_encoder_quant,
    )


def _refuse_lora_fallback(
    fam: DiffusionFamily,
    choice: str,
    *,
    with_loras: bool,
    model_kind: Optional[str],
    gguf_filename: Optional[str],
    engine: Optional[str],
) -> None:
    if not with_loras or mlx_mode() != MLX_FORCE:
        return
    if not mlx_selection(fam, model_kind = model_kind, gguf_filename = gguf_filename, engine = engine)[0]:
        return
    from .diffusion_lora import supports_lora

    if supports_lora(engine = choice, family = fam.name, model_kind = "gguf", transformer_quant = None):
        return
    via = "the native sd.cpp engine" if choice == ENGINE_SD_CPP else "the diffusers engine"
    raise ValueError(
        "LoRA adapters are not supported on the MLX engine yet, and this load would fall back to "
        f"{via}, which cannot apply them here either. Load it without LoRA adapters."
    )


def _note_mlx_refusal(reason: Optional[str]) -> None:
    global _mlx_fallback_reason
    with _lock:
        _mlx_fallback_reason = reason
    if reason:
        if mlx_mode() == MLX_FORCE:
            logger.warning("UNSLOTH_DIFFUSION_MLX=1 but the MLX engine is not used: %s", reason)
        else:
            logger.info("MLX engine not used for this load: %s", reason)


ENGINE_CHOICES: tuple[str, ...] = ("auto", ENGINE_DIFFUSERS, ENGINE_SD_CPP)


def env_forced_engine() -> Optional[str]:
    forced = os.environ.get("UNSLOTH_DIFFUSION_ENGINE", "auto").strip().lower()
    return forced if forced in (ENGINE_DIFFUSERS, ENGINE_SD_CPP) else None


def _requested_engine(engine: Optional[str]) -> Optional[str]:
    pick = (engine or "auto").strip().lower()
    if pick not in ENGINE_CHOICES:
        raise ValueError(f"engine must be one of {', '.join(ENGINE_CHOICES)} (got {engine!r}).")
    if pick == "auto" or env_forced_engine() is not None:
        return None
    return pick


def _engine_config(engine: Optional[str] = None) -> tuple[str, str, bool]:
    forced = os.environ.get("UNSLOTH_DIFFUSION_ENGINE", "auto").strip().lower()
    requested = _requested_engine(engine)
    if requested is not None:
        forced = requested
    sd_cpp = os.environ.get("UNSLOTH_DIFFUSION_SD_CPP", "auto").strip().lower()
    mps = os.environ.get("UNSLOTH_DIFFUSION_SD_CPP_MPS", "0").strip().lower() in _ENABLE_TOKENS
    return forced, sd_cpp, mps


def engine_for(name: str) -> Any:
    """Does not activate the engine: activating unloads the resident model."""
    if name == ENGINE_SD_CPP:
        from core.inference.sd_cpp_backend import get_sd_cpp_backend
        return get_sd_cpp_backend()
    if name == ENGINE_MLX:
        if mlx_mode() == MLX_AUTO:
            from core.inference.mlx_diffusion_routing import get_routed_mlx_engine
            return get_routed_mlx_engine()
        from core.inference.mlx_diffusion_backend import get_mlx_diffusion_backend
        return get_mlx_diffusion_backend()
    from core.inference.diffusion import get_diffusion_backend

    return get_diffusion_backend()


def get_active_diffusion_engine() -> Any:
    return engine_for(_active_engine_name)


_ENGINE_SINGLETONS = (
    ("core.inference.diffusion", "_diffusion_backend"),
    ("core.inference.sd_cpp_backend", "_sd_cpp_backend"),
    ("core.inference.mlx_diffusion_backend", "_mlx_diffusion_backend"),
)


def _engine_serves_account(engine: Any, account_id: str) -> bool:
    if getattr(engine, "_active_generate_account", None) == account_id:
        return True
    lanes = getattr(engine, "_replica_backends", None)
    if any(
        getattr(lane, "_active_generate_account", None) == account_id
        for lane in (lanes() if callable(lanes) else ())
    ):
        return True
    for attr in ("_replica_generate_cancels", "_generate_riders", "_coalesce_waiters"):
        tracked = getattr(engine, attr, None)
        if tracked and account_id in list(tracked.values()):
            return True
    for attr in ("_card_replica_pool", "_replicas"):
        pool = getattr(engine, attr, None)
        if pool is not None and pool.has_waiting_account(account_id):
            return True
    return False


def cancel_generation_for_account(account_id: str) -> bool:
    """Checks every engine for an image generation: a deselected engine can still be draining."""
    cancelled = False
    for module_name, attribute in _ENGINE_SINGLETONS:
        module = sys.modules.get(module_name)
        engine = getattr(module, attribute, None) if module is not None else None
        if engine is None:
            continue
        if not _engine_serves_account(engine, account_id):
            continue
        if engine.cancel_generate(expected_account = account_id):
            cancelled = True
    routing = sys.modules.get("core.inference.mlx_diffusion_routing")
    routed = getattr(routing, "_routed_mlx_engine", None) if routing is not None else None
    if routed is not None and routed._active_generate_account == account_id:
        if routed.cancel_generate(expected_account = account_id):
            cancelled = True
    return cancelled


def retire_load_for_account(account_id: str) -> bool:
    from hub.services.models.account_access import retire_media_load

    retired = False
    for module_name, attribute in _ENGINE_SINGLETONS:
        module = sys.modules.get(module_name)
        engine = getattr(module, attribute, None) if module is not None else None
        if retire_media_load("diffusion", account_id, engine):
            retired = True
    return retired


def active_engine_name() -> str:
    return _active_engine_name


def _activate(name: str, reason: Optional[str]) -> Any:
    global _active_engine_name, _fallback_reason
    with _transition_lock:
        engine_to_unload = None
        old_name = None
        with _lock:
            if name != _active_engine_name:
                engine_to_unload = get_active_diffusion_engine()
                old_name = _active_engine_name
            else:
                _fallback_reason = reason if name == ENGINE_DIFFUSERS else None
        check = before_engine_switch.get() if engine_to_unload is not None else None
        if check is not None:
            check()
        if engine_to_unload is not None:
            # A FLUX.3 upsampler warm start holds the slot the unload waits on.
            _upsampler = sys.modules.get("core.inference.flux3_prompt_upsampler")
            if _upsampler is not None:
                try:
                    _upsampler.cancel_warm_start()
                except Exception as exc:  # noqa: BLE001 - the start times out on its own
                    logger.warning("could not cancel a prompt upsampler warm start: %s", exc)
            # Publish after the unload, or the evictor would target the new empty engine.
            try:
                engine_to_unload.unload()
            except Exception as exc:
                # Publishing now would hide the leaked old model from the evictor.
                logger.error("failed to unload previous engine %s: %s", old_name, exc)
                raise RuntimeError(
                    f"Could not switch the diffusion engine to {name}: unloading the current "
                    f"{old_name} model failed ({exc}). The current model is still loaded; "
                    "unload it and try again."
                ) from exc
            with _lock:
                _active_engine_name = name
                _fallback_reason = reason if name == ENGINE_DIFFUSERS else None
        if name == ENGINE_SD_CPP:
            logger.info("diffusion engine: sd_cpp")
        elif name == ENGINE_MLX:
            logger.info("diffusion engine: mlx")
        else:
            logger.info("diffusion engine: diffusers (%s)", reason or "selected")
        return get_active_diffusion_engine()


def begin_load_on(expected_engine: Any, start: Callable[[], Any]) -> Any:
    """A second load can switch engines in the start gap, so re-check under the lock."""
    with _transition_lock:
        if expected_engine is not get_active_diffusion_engine():
            raise RuntimeError(
                "The diffusion engine changed while this load was starting. Retry the load."
            )
        return start()


def _selected_card(gpu_ordinal) -> Optional[str]:
    """Takes a resolved ordinal (None = all cards): ranking uses free VRAM, so re-deriving could differ."""
    if gpu_ordinal is None:
        return None
    try:
        from core.inference.sd_cpp_backend import selected_card_identity
        return selected_card_identity(gpu_ordinal)
    except Exception:  # noqa: BLE001
        return None


# Committed to _engine_pick only once the load's state is published: (pick, engine, prior state).
_pending_engine_pick: Optional[tuple[Optional[str], Any, Any]] = None


def _settle_engine_pick_locked() -> None:
    global _engine_pick, _pending_engine_pick
    if _pending_engine_pick is None:
        return
    pick, engine, before = _pending_engine_pick
    current = getattr(engine, "_state", None)
    # A dead snapshot means the old state is gone, so any published state is new.
    if isinstance(before, weakref.ReferenceType):
        before = before()
    if current is not None and current is not before:
        _engine_pick = pick
        _pending_engine_pick = None


_NO_SNAPSHOT = object()


def loaded_state_of(engine: Any) -> Any:
    """Held weakly: a strong reference would pin the old pipeline's VRAM."""
    state = getattr(engine, "_state", None)
    if state is None:
        return None
    try:
        return weakref.ref(state)
    except TypeError:
        return state


def note_engine_pick(
    engine: Optional[str],
    loaded_by: Any = None,
    before: Any = _NO_SNAPSHOT,
) -> None:
    """Take ``before`` before the load's worker starts: a cached load can publish before ``begin_load`` returns."""
    global _engine_pick, _pending_engine_pick
    pick = _requested_engine(engine)
    with _lock:
        _settle_engine_pick_locked()
        if loaded_by is None:
            _engine_pick = pick
            _pending_engine_pick = None
        else:
            prior = loaded_state_of(loaded_by) if before is _NO_SNAPSHOT else before
            _pending_engine_pick = (pick, loaded_by, prior)
            _settle_engine_pick_locked()


def select_and_activate_engine(
    fam: DiffusionFamily,
    *,
    hf_token: Optional[str] = None,
    model_kind: Optional[str] = None,
    gpu_ordinal: Optional[int] = None,
    before_fallback: Optional[Callable[[], None]] = None,
    gguf_filename: Optional[str] = None,
    engine: Optional[str] = None,
    with_loras: bool = False,
    mlx_blocker: Optional[str] = None,
    outgrows_torch: bool = False,
) -> Any:
    """Refusals raise, and fallbacks are decided, before the resident model is unloaded."""
    requested = _requested_engine(engine)
    refuse_engine_pick(fam, engine = engine, model_kind = model_kind)
    use_mlx, mlx_refusal = mlx_selection(
        fam,
        model_kind = model_kind,
        gguf_filename = gguf_filename,
        engine = requested,
        with_loras = with_loras,
        load_blocker = mlx_blocker,
    )
    _note_mlx_refusal(mlx_refusal)
    if use_mlx:
        return _activate(ENGINE_MLX, None)
    if model_kind and model_kind != "gguf":
        refuse_cpu_dense_image_pick(fam, model_kind)
        return _activate(ENGINE_DIFFUSERS, f"non-GGUF load ({model_kind}) requires diffusers")

    forced, sd_cpp_pref, mps_enabled = _engine_config(engine)
    _refuse_cpu_gguf_off_native(fam, model_kind, forced, sd_cpp_pref)

    if forced == ENGINE_DIFFUSERS:
        return _activate(
            ENGINE_DIFFUSERS,
            "selected for this load"
            if requested == ENGINE_DIFFUSERS
            else "forced (UNSLOTH_DIFFUSION_ENGINE=diffusers)",
        )

    lora_guard = functools.partial(
        _refuse_lora_fallback,
        fam,
        with_loras = with_loras,
        model_kind = model_kind,
        gguf_filename = gguf_filename,
        engine = requested,
    )
    prefer_native = forced == ENGINE_SD_CPP
    if sd_cpp_pref in _DISABLE_TOKENS and not prefer_native:
        lora_guard(ENGINE_DIFFUSERS)
        return _activate(ENGINE_DIFFUSERS, "native engine disabled (UNSLOTH_DIFFUSION_SD_CPP=0)")
    if native_gguf_only(fam, model_kind):
        prefer_native = True

    target = resolve_diffusion_device_target()
    backend = target.backend
    off_torch = off_torch_sd_cpp_device(backend)
    if off_torch is not None:
        # A card torch cannot see is only reachable natively, and torch's ordinals name other cards.
        prefer_native = True
        gpu_ordinal = None
    mps_native = backend == "mps" and mps_enabled
    prefer_native = prefer_native or outgrows_torch
    policy_eligible = backend == "cpu" or mps_native or prefer_native
    fam_ok = family_sd_cpp_supported(fam)

    binary = None
    server_binary = None
    incapable_build = False
    clear_native_start_failure()
    if policy_eligible and fam_ok:
        selected_card = _selected_card(gpu_ordinal)
        install_accelerator = image_build_accelerator(backend, selected_card, fam)
        if off_torch is not None:
            install_accelerator = preferred_accelerator(off_torch.accelerator, selected_card)
        # Offline an ensure returns the condemned ROCm build; a deferred upgrade keeps native.
        upgrade_is_deferred = _managed_tree_in_use() and _install_allowed()

        def _accept(candidate):
            if candidate and upgrade_is_deferred:
                return candidate
            wrong_build = off_torch_build_mismatch(off_torch, candidate)
            if wrong_build:
                logger.warning(
                    "%s is the %s sd.cpp build; %s needs %s",
                    candidate,
                    wrong_build,
                    off_torch.label,
                    off_torch.accelerator,
                )
                return None
            usable = usable_or_recorded_failure(candidate, install_accelerator, selected_card)
            if candidate and not usable:
                note_native_start_failure(
                    NATIVE_FAILURE_EXEC,
                    f"{os.path.basename(str(candidate))} is a build this device already recorded as unable to run",
                )
            return usable

        # A CPU torch has nothing else on the card: a GPU build that cannot start steps down now.
        for _rung in range(2):
            server_binary = _accept(
                ensure_sd_server_binary(
                    allow_install = _install_allowed(),
                    accelerator = install_accelerator,
                )
            )
            unlaunchable_server: Optional[str] = None
            if server_binary and not _server_binary_runnable(server_binary):
                logger.warning(
                    "sd-server at %s is present but not runnable; not using it", server_binary
                )
                unlaunchable_server = server_binary
                server_binary = None
            binary = _accept(
                ensure_sd_cpp_binary(
                    allow_install = _install_allowed() and server_binary is None,
                    accelerator = install_accelerator,
                )
            )
            unlaunchable_cli: Optional[str] = None
            if binary and SdCppEngine(binary = binary).version() is None:
                logger.warning("sd-cli at %s is present but not runnable; not using it", binary)
                _server_binary_runnable(binary)
                unlaunchable_cli = binary
                binary = None
            if (
                binary is None
                and server_binary is None
                and (unlaunchable_cli or unlaunchable_server)
            ):
                # One strike per bundle, only when neither executable runs.
                note_unlaunchable_accelerator_build(
                    unlaunchable_cli or unlaunchable_server, card = selected_card
                )
                stepped = image_build_accelerator(backend, selected_card, fam)
                if (
                    backend == "cpu"
                    and off_torch is None
                    and _rung == 0
                    and stepped != install_accelerator
                ):
                    logger.warning(
                        "the %s sd.cpp build cannot start here; using the %s build",
                        install_accelerator,
                        stepped,
                    )
                    install_accelerator = stepped
                    continue
            break
        for name, candidate in (("sd-server", server_binary), ("sd-cli", binary)):
            if candidate and not sd_cpp_binary_runs_family(candidate, fam):
                incapable_build = True
                logger.warning(
                    "%s at %s predates %s support; using diffusers. Reinstall the native engine "
                    "(delete the managed stable-diffusion.cpp install, or point SD_CLI_PATH at a "
                    "build from after upstream added it) to use it here",
                    name,
                    candidate,
                    fam.name,
                )
                if name == "sd-server":
                    server_binary = None
                else:
                    binary = None

    native_available = bool(binary or server_binary) and policy_eligible and fam_ok
    choice = select_diffusion_engine(
        backend, native_available = native_available, prefer_native = prefer_native
    )
    if choice == ENGINE_SD_CPP:
        lora_guard(choice)
        if outgrows_torch:
            logger.info(
                "%s is too large for PyTorch here; using the native engine (Engine: Diffusers keeps PyTorch)",
                gguf_filename,
            )
        return _activate(ENGINE_SD_CPP, None)

    if not policy_eligible:
        reason = f"GPU backend '{backend}' uses diffusers"
    elif not fam_ok:
        reason = f"family '{fam.name}' has no native sd.cpp asset mapping"
    elif incapable_build:
        reason = f"the installed sd.cpp build predates '{fam.name}' support"
    elif not (binary or server_binary):
        reason = "native sd.cpp binary unavailable"
    else:
        reason = "diffusers selected"
    if off_torch is not None:
        reason = f"{reason}; UNSLOTH_DIFFUSION_SD_CPP_DEVICE={off_torch.label} not honoured"
        logger.warning("image load stays on torch's device: %s", reason)
    if cpu_gguf_native_only(fam, model_kind, backend):
        # Before lora_guard, so a CPU-only GGUF gets the actionable reason.
        raise ValueError(cpu_gguf_refusal(reason))
    lora_guard(choice)
    if requested == ENGINE_SD_CPP or outgrows_torch or native_gguf_only(fam, model_kind):
        # Refuse before anything unloads rather than silently fall back to diffusers.
        failure = None if binary or server_binary else last_native_start_failure()
        detail = f" ({failure[1]})" if failure and not incapable_build else ""
        why = " and PyTorch needs more memory than this PC has" if outgrows_torch else ""
        raise ValueError(
            f"The native sd.cpp engine cannot load this model here: {reason}{detail}{why}."
        )
    if before_fallback is not None:
        before_fallback()
    return _activate(ENGINE_DIFFUSERS, reason)


NO_ENGINE_PACKAGE_CODE = "no-engine-package"


class NativePackageMissing(ValueError):
    """No sd.cpp build exists for this host, so the pick must be refused before anything is downloaded."""


def native_package_refusal(
    fam: Optional[DiffusionFamily],
    *,
    model_kind: Optional[str] = "gguf",
    gpu_ordinal: Optional[int] = None,
    outgrows_torch: bool = False,
) -> Optional[str]:
    if fam is None or model_kind != "gguf" or not family_sd_cpp_supported(fam):
        return None
    target = resolve_diffusion_device_target()
    if off_torch_sd_cpp_device(target.backend) is not None:
        gpu_ordinal = None
    accelerator = image_build_accelerator(target.backend, _selected_card(gpu_ordinal), fam)
    if not native_package_missing(accelerator) or native_binary_installed(
        gpu_ordinal = gpu_ordinal, fam = fam
    ):
        return None
    label = getattr(fam, "label", None) or fam.name
    head = (
        f"This {label} GGUF cannot run on this PC: it needs stable-diffusion.cpp, which has no package for "
        f"{native_host_label(accelerator)}."
    )
    from .torch_free import torch_absent

    if torch_absent():
        return f"{head} Every other version needs PyTorch, which this install does not have: upgrade to the full install."
    runs_in_torch = family_pipeline_available(fam) and not pipeline_device_refused(
        fam, getattr(target, "device", None)
    )
    if not runs_in_torch:
        return f"{head} {label} has no other way to run here."
    if outgrows_torch:
        return f"{head} Diffusers could run it, but needs more memory than this PC has."
    if not native_gguf_only(fam, model_kind):
        return f"{head} Set the engine to Auto: Diffusers runs the same file."
    formats = [q.upper() for q in ("fp8", "int8") if q in dict(getattr(fam, "prequant_repos", ()))]
    files = f" ({' or '.join(formats)} file)" if formats else ""
    return f"{head} Pick {fam.base_repo} instead, which runs here with Diffusers{files}."


def native_gguf_only(fam: Optional[DiffusionFamily], model_kind: Optional[str]) -> bool:
    return model_kind == "gguf" and bool(getattr(fam, "native_transformer_files_only", False))


# "1" lifts the CPU-only GGUF rule (restores the diffusers route).
CPU_GGUF_DIFFUSERS_FALLBACK_ENV = "UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK"

_CPU_GGUF_DIFFUSERS_PICKED = "diffusers picked"
_CPU_GGUF_DIFFUSERS_PINNED = "diffusers pinned"
_CPU_GGUF_NATIVE_DISABLED = "native disabled"

# Native-GGUF families with no GGUF row in model-catalog.ts: a CPU refusal must not point at one.
CPU_NO_CURATED_GGUF_IMAGE_FAMILIES = frozenset({"krea-2"})

_VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def cpu_gguf_rule_enabled() -> bool:
    return os.environ.get(CPU_GGUF_DIFFUSERS_FALLBACK_ENV, "").strip().lower() not in _ENABLE_TOKENS


def cpu_gguf_native_only(
    fam: Optional[DiffusionFamily], model_kind: Optional[str], backend: Optional[str]
) -> bool:
    """Diffusers would fetch the dense bf16 encoder on CPU-only torch."""
    if model_kind != "gguf" or backend != "cpu" or fam is None or not cpu_gguf_rule_enabled():
        return False
    return family_sd_cpp_supported(fam)


def host_runs_gguf_native_only() -> bool:
    """Host-level form for the Images page (no family check). Never raises; probe-free, as a status poll asks it."""
    if not cpu_gguf_rule_enabled():
        return False
    return diffusion_target_is_cpu()


def _refuse_cpu_gguf_diffusers(
    fam: Optional[DiffusionFamily], model_kind: Optional[str], why: str
) -> None:
    if model_kind != "gguf" or fam is None or not cpu_gguf_rule_enabled():
        return
    if cpu_gguf_native_only(fam, model_kind, resolve_diffusion_device_target().backend):
        raise ValueError(cpu_gguf_refusal(why))


def refuse_cpu_dense_image_pick(fam: Optional[DiffusionFamily], model_kind: Optional[str]) -> None:
    """Must match the picker's host-artifact-policy ``cpu-only``."""
    if fam is None or model_kind in (None, "", "gguf") or not cpu_gguf_rule_enabled():
        return
    if not family_sd_cpp_supported(fam):
        return
    if resolve_diffusion_device_target().backend != "cpu":
        return
    label = getattr(fam, "label", None) or fam.name
    head = f"This device has no GPU PyTorch can use, so {label} runs only as a GGUF on the native engine (sd.cpp)."
    if fam.name in CPU_NO_CURATED_GGUF_IMAGE_FAMILIES:
        raise ValueError(
            f"{head} Studio's model list has no {label} GGUF yet, so the picker offers nothing for it here: load a "
            f"{label} GGUF from the Hub by its repo id, or use a machine with a supported GPU."
        )
    raise ValueError(
        f"{head} Pick one of its GGUF files instead of the full-precision or FP8 / INT8 checkpoint."
    )


def _refuse_cpu_gguf_off_native(
    fam: Optional[DiffusionFamily], model_kind: Optional[str], forced: str, sd_cpp_pref: str
) -> None:
    if forced == ENGINE_DIFFUSERS:
        _refuse_cpu_gguf_diffusers(fam, model_kind, _CPU_GGUF_DIFFUSERS_PINNED)
    elif sd_cpp_pref in _DISABLE_TOKENS and forced != ENGINE_SD_CPP:
        _refuse_cpu_gguf_diffusers(fam, model_kind, _CPU_GGUF_NATIVE_DISABLED)


def cpu_gguf_refusal(reason: str) -> str:
    lead = "This device has no GPU PyTorch can use, so GGUF image models run only on the native engine (sd.cpp)."
    if reason == _CPU_GGUF_DIFFUSERS_PICKED:
        return f"{lead} The Diffusers engine is not available for them here; choose Auto or Native (sd.cpp)."
    if reason == _CPU_GGUF_DIFFUSERS_PINNED:
        return f"{lead} The server pins UNSLOTH_DIFFUSION_ENGINE=diffusers; unset it to load this model."
    if reason == _CPU_GGUF_NATIVE_DISABLED:
        return f"{lead} The native engine is disabled on this server (UNSLOTH_DIFFUSION_SD_CPP=0); unset it to load this model."
    if "predates" in reason:
        return (
            f"{lead} The native engine could not start: {reason}. Delete Studio's stable-diffusion.cpp folder so the "
            "current build installs on the next load (or point SD_CLI_PATH at a newer build), then load again."
        )
    failure = last_native_start_failure()
    if failure is not None and failure[0] == NATIVE_FAILURE_DLL:
        fix = (
            "Its DLLs are the ones beside it in Studio's stable-diffusion.cpp folder plus the Microsoft Visual C++ "
            "runtime (MSVCP140.dll, VCRUNTIME140.dll, VCOMP140.dll): delete that folder so it reinstalls, and if the "
            f"error repeats, repair the Visual C++ Redistributable (x64) from {_VC_REDIST_URL}, then load again."
            if sys.platform == "win32"
            else "A library the engine needs is missing or the wrong build; reinstall it and load again."
        )
        return f"{lead} The native engine could not start: {failure[1]}, a DLL it imports could not be loaded. {fix}"
    if failure is not None and failure[0] == NATIVE_FAILURE_INSTALL:
        return (
            f"{lead} The native engine could not be installed: {failure[1]}. Check that this device can reach "
            "github.com (Studio downloads the engine from its GitHub releases), then load again."
        )
    if failure is not None:
        return (
            f"{lead} The native engine could not start: {failure[1]}. Delete Studio's stable-diffusion.cpp folder "
            "so it reinstalls on the next load, then load again."
        )
    if not _install_allowed():
        return (
            f"{lead} No native engine is installed and automatic install is off (UNSLOTH_DIFFUSION_SD_CPP_INSTALL=0); "
            "unset it or point SD_CLI_PATH at a stable-diffusion.cpp build, then load again."
        )
    return (
        f"{lead} The native engine could not start: {reason}, and no start or install failure was recorded for it. "
        "The Studio log lines for sd-cli / sd-server name the cause; load again once it is fixed."
    )


def refuse_engine_pick(
    fam: Optional[DiffusionFamily], *, engine: Optional[str], model_kind: Optional[str]
) -> None:
    """Side-effect-free ValueError for an unservable explicit engine pick; the binary-dependent refusal comes later."""
    requested = _requested_engine(engine)
    if requested == ENGINE_SD_CPP:
        if model_kind and model_kind != "gguf":
            raise ValueError("The native sd.cpp engine loads GGUF models only.")
        # The UNSLOTH_DIFFUSION_ENGINE=sd_cpp pin overrides the disable: it made ``requested`` None above.
        if _engine_config()[1] in _DISABLE_TOKENS:
            raise ValueError(
                "The native sd.cpp engine is disabled on this server (UNSLOTH_DIFFUSION_SD_CPP=0)."
            )
        if fam is not None and not family_sd_cpp_supported(fam):
            raise ValueError(
                f"The native sd.cpp engine has no support for the {fam.name} model family."
            )
    elif requested == ENGINE_DIFFUSERS:
        if native_gguf_only(fam, model_kind):
            raise ValueError(
                f"Diffusers cannot load a {fam.name} GGUF; use the Auto or native engine, or the pipeline repo."
            )
        _refuse_cpu_gguf_diffusers(fam, model_kind, _CPU_GGUF_DIFFUSERS_PICKED)
        if fam is not None and not family_pipeline_available(fam):
            raise ValueError(
                f"Diffusers cannot build the {fam.name} model family with the installed version; "
                "use the Auto or native engine."
            )


def refuse_diffusers_without_torch(
    fam: Optional[DiffusionFamily],
    model_kind: Optional[str],
    engine_name: Optional[str] = None,
) -> None:
    from .torch_free import torch_absent, torch_required
    if (fam is None or model_kind != "gguf" or engine_name == ENGINE_DIFFUSERS) and torch_absent():
        missing = native_package_refusal(fam, model_kind = model_kind)
        if missing is not None:
            raise NativePackageMissing(missing)
        raise torch_required(fam is not None and family_sd_cpp_supported(fam))


def native_binary_installed(
    *,
    gpu_ordinal: Optional[int] = None,
    fam: Optional[DiffusionFamily] = None,
    build_for: Optional[DiffusionFamily] = None,
) -> bool:
    """Never installs a binary. ``build_for`` (default ``fam``) picks the build."""
    backend = resolve_diffusion_device_target().backend
    off_torch = off_torch_sd_cpp_device(backend)
    if off_torch is not None:
        gpu_ordinal = None
    selected_card = _selected_card(gpu_ordinal)
    install_accelerator = image_build_accelerator(backend, selected_card, build_for or fam)

    def _usable(candidate):
        if off_torch_build_mismatch(off_torch, candidate):
            return None
        return usable_or_recorded_failure(candidate, install_accelerator, selected_card)

    server_binary = _usable(
        ensure_sd_server_binary(allow_install = False, accelerator = install_accelerator)
    )
    if (
        server_binary
        and _server_binary_runnable(server_binary)
        and (fam is None or sd_cpp_binary_runs_family(server_binary, fam))
    ):
        return True
    binary = _usable(ensure_sd_cpp_binary(allow_install = False, accelerator = install_accelerator))
    if fam is not None and binary and not sd_cpp_binary_runs_family(binary, fam):
        return False
    return bool(binary and SdCppEngine(binary = binary).version() is not None)


def _resident_build_upgrades_on_load(
    gpu_ordinal: Optional[int], fam: Optional[DiffusionFamily] = None
) -> bool:
    backend = resolve_diffusion_device_target().backend
    if off_torch_sd_cpp_device(backend) is not None:
        gpu_ordinal = None
    card = _selected_card(gpu_ordinal)
    accelerator = image_build_accelerator(backend, card, fam)
    resident = ensure_sd_server_binary(
        allow_install = False, accelerator = accelerator
    ) or ensure_sd_cpp_binary(allow_install = False, accelerator = accelerator)
    if not resident:
        return False
    if _pin_moved(resident, accelerator):
        return True
    # The family's mirror build replaces a resident build of the plain request (upstream ROCm).
    return accelerator != preferred_accelerator(
        image_install_accelerator(backend), card
    ) and _accelerator_changed(resident, accelerator)


def predict_engine(
    fam: DiffusionFamily,
    *,
    model_kind: Optional[str] = None,
    gpu_ordinal: Optional[int] = None,
    gguf_filename: Optional[str] = None,
    engine: Optional[str] = None,
    with_loras: bool = False,
    mlx_blocker: Optional[str] = None,
    outgrows_torch: bool = False,
) -> str:
    """Must match selection: the engines need different files (sd.cpp a single-file VAE and text encoders)."""
    requested = _requested_engine(engine)
    refuse_engine_pick(fam, engine = engine, model_kind = model_kind)
    if mlx_selection(
        fam,
        model_kind = model_kind,
        gguf_filename = gguf_filename,
        engine = requested,
        with_loras = with_loras,
        load_blocker = mlx_blocker,
    )[0]:
        return ENGINE_MLX
    if model_kind and model_kind != "gguf":
        refuse_cpu_dense_image_pick(fam, model_kind)
        return ENGINE_DIFFUSERS

    forced, sd_cpp_pref, mps_enabled = _engine_config(engine)
    _refuse_cpu_gguf_off_native(fam, model_kind, forced, sd_cpp_pref)
    if forced == ENGINE_DIFFUSERS:
        return ENGINE_DIFFUSERS
    lora_guard = functools.partial(
        _refuse_lora_fallback,
        fam,
        with_loras = with_loras,
        model_kind = model_kind,
        gguf_filename = gguf_filename,
        engine = requested,
    )
    prefer_native = forced == ENGINE_SD_CPP
    if sd_cpp_pref in _DISABLE_TOKENS and not prefer_native:
        lora_guard(ENGINE_DIFFUSERS)
        return ENGINE_DIFFUSERS
    if native_gguf_only(fam, model_kind):
        prefer_native = True

    backend = resolve_diffusion_device_target().backend
    if off_torch_sd_cpp_device(backend) is not None:
        prefer_native = True
        gpu_ordinal = None
    mps_native = backend == "mps" and mps_enabled
    prefer_native = prefer_native or outgrows_torch
    policy_eligible = backend == "cpu" or mps_native or prefer_native
    if not (policy_eligible and family_sd_cpp_supported(fam)):
        lora_guard(ENGINE_DIFFUSERS)
        return ENGINE_DIFFUSERS

    # A permitted install counts as available only where selection would actually perform one.
    # ``ensure_*_binary`` keeps a runnable build of the right accelerator untouched, so a resident
    # build that cannot run this family is never upgraded away, and predicting native for it would
    # stage sd-cli's companions for a load the router sends to diffusers. With nothing resident (or
    # a moved pin) the install lands on the pinned prebuilt, which is current by definition.
    clear_native_start_failure()
    package_refusal = native_package_refusal(
        fam, model_kind = "gguf", gpu_ordinal = gpu_ordinal, outgrows_torch = outgrows_torch
    )
    native_available = native_binary_installed(gpu_ordinal = gpu_ordinal, fam = fam) or (
        _install_allowed()
        and package_refusal is None
        and (
            not native_binary_installed(gpu_ordinal = gpu_ordinal, build_for = fam)
            or _resident_build_upgrades_on_load(gpu_ordinal, fam)
        )
    )
    choice = select_diffusion_engine(
        backend, native_available = native_available, prefer_native = prefer_native
    )
    if choice != ENGINE_SD_CPP and cpu_gguf_native_only(fam, model_kind, backend):
        installed = native_binary_installed(gpu_ordinal = gpu_ordinal, build_for = fam)
        raise ValueError(
            cpu_gguf_refusal(
                f"the installed sd.cpp build predates '{fam.name}' support"
                if installed
                else "native sd.cpp binary unavailable"
            )
        )
    if choice != ENGINE_SD_CPP and (
        requested == ENGINE_SD_CPP or outgrows_torch or native_gguf_only(fam, model_kind)
    ):
        if package_refusal is not None:
            raise NativePackageMissing(package_refusal)
        # Planning diffusers here would stage GB for a load that cannot run.
        why = (
            "native sd.cpp binary unavailable"
            if requested == ENGINE_SD_CPP
            else f"no usable sd.cpp build here supports '{fam.name}'"
        )
        raise ValueError(f"The native sd.cpp engine cannot load this model here: {why}.")
    lora_guard(choice)
    return choice


def family_buildable_here(
    fam: Optional[DiffusionFamily],
    *,
    model_kind: Optional[str],
    gguf_filename: Optional[str] = None,
    provisional: bool = False,
) -> bool:
    """Shared by the listing routes and ``validate_load_request`` so they cannot disagree."""
    if fam is None:
        return False

    def predicts(engine_name: str, **kwargs) -> bool:
        if provisional:
            return True
        try:
            return predict_engine(fam, model_kind = "gguf", **kwargs) == engine_name
        except Exception:  # noqa: BLE001 -- refused or unprobeable: not buildable by that engine
            return False

    if native_gguf_only(fam, model_kind):
        return predicts(ENGINE_SD_CPP)
    if family_pipeline_available(fam):
        return True
    if (
        model_kind == "gguf"
        and gguf_filename
        and family_mlx_supported(fam)
        and predicts(ENGINE_MLX, gguf_filename = gguf_filename)
    ):
        return True
    if model_kind != "gguf" or not family_sd_cpp_supported(fam):
        return False
    return predicts(ENGINE_SD_CPP)


@functools.cache
def _supported_family_capabilities() -> tuple[str, ...]:
    return tuple(pipeline_available_family_names())


def annotate_status(status: dict[str, Any]) -> dict[str, Any]:
    out = dict(status)
    out["engine"] = _active_engine_name
    out["fallback_reason"] = _fallback_reason
    out["mlx_fallback_reason"] = _mlx_fallback_reason
    out["supported_families"] = list(_supported_family_capabilities())
    # The family override picker classes an opaque folder as a modular pipeline only for these (FLUX.3).
    out["modular_families"] = list(modular_image_family_names(_supported_family_capabilities()))
    # Pure: no binary or cache probe on a status poll.
    from .flux3_prompt_upsampler import family_capabilities

    out.update(family_capabilities(out.get("family") if out.get("loaded") else None))
    out.update(engine_choice_status(out))
    return out


def engine_choice_status(status: dict[str, Any]) -> dict[str, Any]:
    """The sd.cpp binary is checked on reload, not on a status poll."""
    from .diffusion_lora import NATIVE_LORA_FAMILIES, supports_lora

    fam = None
    if status.get("loaded") and status.get("model_kind") == "gguf" and status.get("family"):
        try:
            from .diffusion_families import detect_family
            fam = detect_family("", override = status.get("family"))
        except Exception:  # noqa: BLE001 -- an unknown family reads as not eligible
            fam = None
    # Separate text-encoder / VAE files load on diffusers only; a native reload of this build is refused.
    native_disabled = (
        _engine_config()[1] in _DISABLE_TOKENS and env_forced_engine() != ENGINE_SD_CPP
    )
    native_eligible = (
        fam is not None
        and not native_disabled
        and family_sd_cpp_supported(fam)
        and not status.get("component_files")
    )
    # PyTorch takes LoRAs on these families, and is far faster on a card.
    lora_via_native = bool(
        native_eligible
        and fam.name not in NATIVE_LORA_FAMILIES
        and status.get("engine") != ENGINE_SD_CPP
        and not status.get("supports_lora")
        and supports_lora(
            engine = ENGINE_SD_CPP, family = fam.name, model_kind = "gguf", transformer_quant = None
        )
    )
    out: dict[str, Any] = {
        "engine_forced": env_forced_engine(),
        "native_engine_eligible": native_eligible,
        "lora_via_native": lora_via_native,
    }
    from .torch_free import torch_absent

    # The pages grey these for a load that runs on the native engine; without PyTorch that is every load.
    runs_native = status.get("loaded") and status.get("engine") == ENGINE_SD_CPP
    if native_eligible or runs_native or torch_absent():
        from .native_unused_settings import IMAGE_SPEEDS, unused_settings
        out["native_unused_settings"] = unused_settings(IMAGE_SPEEDS)
    if native_eligible:
        # Only when eligible: on an idle poll this would import torch for every open chat page.
        out["gguf_diffusers_allowed"] = not host_runs_gguf_native_only()
        if (
            runs_native
            and out["gguf_diffusers_allowed"]
            and out["engine_forced"] != ENGINE_SD_CPP
            and not torch_absent()
        ):
            from .diffusion import _family_workflows
            have = status.get("workflows") or ()
            out["workflows_on_other_engine"] = [w for w in _family_workflows(fam) if w not in have]
    if status.get("loaded") and status.get("engine"):
        resolved = dict(status.get("resolved") or {})
        resolved["engine"] = _engine_resolved(status.get("engine"))
        out["resolved"] = resolved
    return out


def _engine_resolved(active: str) -> dict[str, Any]:
    forced = env_forced_engine()
    with _lock:
        _settle_engine_pick_locked()
        committed = _engine_pick
    pick = None if forced else committed
    if pick:
        reason = "selected for this load"
    elif forced:
        reason = f"pinned by UNSLOTH_DIFFUSION_ENGINE={forced}"
    elif active == ENGINE_SD_CPP:
        reason = "native sd.cpp engine chosen for this host"
    elif active == ENGINE_MLX:
        reason = (
            "MLX engine (UNSLOTH_DIFFUSION_MLX=1)"
            if mlx_mode() == MLX_FORCE
            else "MLX engine on Apple Silicon; diffusers serves what MLX cannot"
        )
    else:
        reason = _fallback_reason or "diffusers selected"
    return {
        "value": active,
        "requested": pick,
        "source": "explicit" if pick else "auto",
        "status": "applied",
        "reason": reason,
    }


def active_status() -> dict[str, Any]:
    return annotate_status(get_active_diffusion_engine().status())
