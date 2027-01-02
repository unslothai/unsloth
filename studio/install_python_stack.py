#!/usr/bin/env python3

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Installs Unsloth Studio's Python dependencies. setup.sh and setup.ps1 call it with the venv's `pip` and `python` on PATH."""

from __future__ import annotations

import ast
import atexit
import contextlib
import functools
import glob
import importlib
import importlib.metadata
import importlib.util
import json
import locale
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import time
import urllib.parse
from pathlib import Path

_STUDIO_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _STUDIO_DIR / "backend"
for _dir in (_BACKEND_DIR, _STUDIO_DIR):
    # -P / PYTHONSAFEPATH drops the script directory, so do not rely on sys.path[0].
    if str(_dir) not in sys.path:
        sys.path.insert(1, str(_dir))

import install_manifest  # noqa: E402

# Its import lets Windows and macOS check certificates; an unreadable store must not stop the install.
with contextlib.suppress(Exception):
    import prebuilt_core  # noqa: F401

try:
    import nvidia_probe as _nvidia_probe  # noqa: E402
except Exception:
    _nvidia_probe = None


def _nvidia_library_inventory():
    return _nvidia_probe.probe() if _nvidia_probe is not None else None


from backend.utils.code_integrity import code_integrity_block_reason  # noqa: E402
from backend.utils.kernel_install import (
    KERNELS,
    gpu_below_flash_attn_floor,
    install_prebuilt,
    kernel_install_lock,
    uninstall_command,
)
from backend.utils.wheel_utils import (
    I8GEMM_DISTRIBUTION,
    I8GEMM_VERSION,
    flash_attn_package_version,
    flash_attn_wheel_url,
    int8_gemm_platform_supported,
    int8_gemm_wheel_url,
    is_nvidia_woa_flash_attn,
    nvidia_woa_flash_attn_wheel_url,
    TRITON_HELPER_DISTRIBUTION,
    TRITON_HELPER_VERSION,
    triton_helper_wheel_url,
    install_wheel,
    mslk_wheel_url,
    package_installs_offline_env,
    probe_torch_wheel_env,
    url_exists,
    wheel_platform_tag,
    xformers_requires_mslk,
    xformers_torch_requirement_unmet,
    xformers_wheel_url,
)
from backend.utils.subprocess_compat import turn_windows_loader_error_boxes_off  # noqa: E402
from backend.utils.uv_path_safety import uv_safe_path as _uv_safe_path
from backend.utils import rocm_flash_attn as _rocm_flash_attn

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_MAC_INTEL = IS_MACOS and platform.machine() == "x86_64"
IS_MAC_ARM = IS_MACOS and platform.machine() == "arm64"
IS_LINUX = sys.platform.startswith("linux")

# amd-smi auto-elevates on Windows (UAC/DiskPart); RunAsInvoker keeps probes un-elevated.
if IS_WINDOWS:
    os.environ.setdefault("__COMPAT_LAYER", "RunAsInvoker")
# Platforms shipping a torchcodec wheel (aarch64 from 0.11.0); others filter out audio extras.
_PLATFORM_HAS_TORCHCODEC_WHEEL = (
    (IS_LINUX and platform.machine() in {"x86_64", "AMD64", "aarch64", "arm64"})
    or (IS_WINDOWS and platform.machine().lower() in {"amd64", "x86_64"})
    or IS_MAC_ARM
)
PLATFORM_LACKS_TORCHCODEC_WHEEL = not _PLATFORM_HAS_TORCHCODEC_WHEEL


def _machine_arch_from_registry() -> str:
    if not IS_WINDOWS:
        return ""
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ) as key:
            return str(winreg.QueryValueEx(key, "PROCESSOR_ARCHITECTURE")[0] or "")
    except Exception:
        return ""


def _is_windows_arm64() -> bool:
    if not IS_WINDOWS:
        return False
    return any(
        (value or "").strip().lower() in {"arm64", "aarch64"}
        for value in (
            _machine_arch_from_registry(),
            os.environ.get("PROCESSOR_ARCHITEW6432"),
            os.environ.get("PROCESSOR_ARCHITECTURE"),
            platform.machine(),
        )
    )


@functools.lru_cache(maxsize = None)
def _is_win_arm64_interpreter() -> bool:
    if not IS_WINDOWS:
        return False
    try:
        tag = (sysconfig.get_platform() or "").strip().lower()
        if tag:
            return tag == "win-arm64"
    except Exception:
        pass
    return (platform.machine() or "").strip().lower() in {"arm64", "aarch64"}


def _windows_arm64_has_torchaudio() -> bool:
    """A wheel that does not exist makes the torch trio unresolvable."""
    return (os.environ.get("UNSLOTH_WOA_HAS_TORCHAUDIO") or "").strip() == "1"


_ROCM_TORCH_INDEX: dict[tuple[int, int], str] = {
    (7, 2): "rocm7.2",
    (7, 1): "rocm7.1",
    (7, 0): "rocm7.0",
    (6, 4): "rocm6.4",
    (6, 3): "rocm6.3",
    (6, 2): "rocm6.2",
    (6, 1): "rocm6.1",
    (6, 0): "rocm6.0",
}


def _generic_pytorch_rocm_tag(ver: tuple[int, int]) -> str | None:
    return next(
        (t for (maj, mn), t in sorted(_ROCM_TORCH_INDEX.items(), reverse = True) if ver >= (maj, mn)),
        None,
    )


# Automatic generic installs floor to rocm6.4, the generic bitsandbytes wheel's ABI.
_GENERIC_ROCM_BNB_COMPAT_FLOOR = (6, 4)
_GENERIC_ROCM_BNB_COMPAT_TAG = "rocm6.4"


def _automatic_generic_pytorch_rocm_tag(ver: tuple[int, int]) -> str | None:
    tag = _generic_pytorch_rocm_tag(ver)
    if tag is None:
        return None
    key = next((k for k, candidate in _ROCM_TORCH_INDEX.items() if candidate == tag), None)
    if key is not None and key < _GENERIC_ROCM_BNB_COMPAT_FLOOR:
        return _GENERIC_ROCM_BNB_COMPAT_TAG
    return tag


_ROCM_ARCH_INDEX_FLOOR = (7, 13)


def _strix_needs_amd_arch_index(ver: tuple[int, int]) -> bool:
    key = next((k for k in sorted(_ROCM_TORCH_INDEX, reverse = True) if ver >= k), None)
    return key is None or key < _ROCM_ARCH_INDEX_FLOOR


# RDNA 4 below 7.13 uses AMD's per-arch index (TheRock #5284); gfx120X-all is cp310+ only.
_AMD_ARCH_INDEX_FLOOR_GFX: frozenset[str] = frozenset(
    {"gfx1151", "gfx1150", "gfx1152"}
    | ({"gfx1200", "gfx1201"} if sys.version_info >= (3, 10) else set())
)


# Linux: ROCm 7.13 gets some gfx1201 bf16 matmuls wrong; new installs move here. Mirrors install.sh.
_RX9000_GFX: frozenset[str] = frozenset({"gfx1200", "gfx1201"})
_RX9000_INDEX_URL = "https://repo.amd.com/rocm/whl-multi-arch/"
_RX9000_TORCH_PKG_SPEC: "tuple[str, str, str]" = (
    "torch[device-gfx1200,device-gfx1201]>=2.11.0,<2.12.0",
    "torchvision[device-gfx1200,device-gfx1201]>=0.26.0,<0.27.0",
    # 2.11.0.2 is only for ROCm 7.14.0 and does not load beside this torch.
    "torchaudio>=2.11.0,<2.11.0.1",
)


# gfx906: rocm6.4+ wheels fail at first BLAS call. Mirrors install.sh.
_GFX906_LEGACY_TAG = "rocm6.3"


def _gfx906_needs_legacy_index(ver: tuple[int, int]) -> bool:
    key = next((k for k in sorted(_ROCM_TORCH_INDEX, reverse = True) if ver >= k), None)
    return key is not None and key > (6, 3)


def _runtime_target_is_gfx906() -> bool:
    # A mask hiding all GPUs beats the override: no forced reinstall.
    if _visible_masks_select_no_gpu():
        return False
    override = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower().split(":")[0]
    if override:
        return override == "gfx906"
    # Unmasked: on mixed hosts, a mask naming the MI50 would make it seem the sole arch.
    return set(_detect_amd_gfx_codes(ignore_visible_masks = True)) == {"gfx906"}


def _torch_below_211(installed_ver: str) -> bool:
    """Unreadable is not below 2.11: this gates a multi-GB --force-reinstall."""
    _m = re.match(r"\s*(\d+)\.(\d+)", installed_ver or "")
    return bool(_m) and (int(_m.group(1)), int(_m.group(2))) < (2, 11)


# Per-arch leaves needing the torch 2.11 floor (_grouped_mm <2.11 bug); mirrors *FloorMap in
# install.ps1 / setup.ps1. gfx908 / gfx90a stay bare: no Windows wheels, Linux floors via rocm7.2.
_ROCM_GFX_TORCH211_LEAVES: frozenset[str] = frozenset(
    {"gfx120x-all", "gfx1151", "gfx1150", "gfx1152", "gfx103x-all", "gfx110x-all"}
)

_ROCM_KNOWN_TORCH211_VERSIONS: frozenset[tuple[int, int]] = frozenset({(7, 2)})

# AMD per-arch leaves and Windows pins: those indexes stop at 2.11. Matches install.sh's gfx* case.
_ROCM_TORCH211_PKG_SPEC: tuple[str, str, str] = (
    "torch>=2.11.0,<2.12.0",
    "torchvision>=0.26.0,<0.27.0",
    "torchaudio>=2.11.0,<2.12.0",
)
# Kept in step with install.sh's rocm7.2 case.
_ROCM72_TORCH_CEILING: tuple[int, int] = (2, 15)
# WSL stays on 2.11: 2.12+ bundles a librocprofiler-sdk that aborts on DXG at the first CUDA call.
_ROCM72_WSL_TORCH_CEILING: tuple[int, int] = (2, 12)

_ROCM_TORCH_PKG_SPECS: dict[str, tuple[str, str, str]] = {
    # 2.11 floor (the _grouped_mm bug), 2.12-2.14 too (#9932); torchaudio 2.11 is its last release.
    "rocm7.2": (
        "torch>=2.11.0,<2.15.0",
        "torchvision>=0.26.0,<0.30.0",
        "torchaudio>=2.11.0,<2.12.0",
    ),
    # rocm7.1 also serves 2.11: a <2.11 cap would force-reinstall 2.10 over it.
    "rocm7.1": (
        "torch>=2.4,<2.12.0",
        "torchvision>=0.19,<0.27.0",
        "torchaudio>=2.4,<2.12.0",
    ),
    "_default": (
        "torch>=2.4,<2.11.0",
        "torchvision>=0.19,<0.26.0",
        "torchaudio>=2.4,<2.11.0",
    ),
}
_WINDOWS_ROCM_TORCH_PKG_SPECS: dict[str, tuple[str, str, str]] = {
    "gfx1201": _ROCM_TORCH211_PKG_SPEC,
    "gfx1200": _ROCM_TORCH211_PKG_SPEC,
    "gfx1151": _ROCM_TORCH211_PKG_SPEC,
    "gfx1150": _ROCM_TORCH211_PKG_SPEC,
    "gfx1152": _ROCM_TORCH211_PKG_SPEC,
    "gfx1030": _ROCM_TORCH211_PKG_SPEC,
    "gfx1031": _ROCM_TORCH211_PKG_SPEC,
    "gfx1032": _ROCM_TORCH211_PKG_SPEC,
    "gfx1033": _ROCM_TORCH211_PKG_SPEC,
    "gfx1034": _ROCM_TORCH211_PKG_SPEC,
    "gfx1035": _ROCM_TORCH211_PKG_SPEC,
    "gfx1036": _ROCM_TORCH211_PKG_SPEC,
    "gfx1100": _ROCM_TORCH211_PKG_SPEC,
    "gfx1101": _ROCM_TORCH211_PKG_SPEC,
    "gfx1102": _ROCM_TORCH211_PKG_SPEC,
    "gfx1103": _ROCM_TORCH211_PKG_SPEC,
}
# Not rocm7.14.1: its AOTriton mismatch breaks fused SDPA (TheRock#7992).
_ROCM_WINDOWS_MULTIARCH_INDEX_BASE = (
    os.environ.get("UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR")
    or "https://repo.amd.com/rocm/whl-multi-arch"
)
_ROCM_MULTIARCH_TAG = "rocm7.14.0"
_ROCM_MULTIARCH_BROKEN_TAGS = frozenset({"rocm7.14.1"})
_ROCM_MULTIARCH_TORCH_VERSION = "2.11.0"
_ROCM_MULTIARCH_TORCHVISION_VERSION = "0.26.0"
_ROCM_MULTIARCH_TORCHAUDIO_VERSION = "2.11.0"
_ROCM_MULTIARCH_BUILD = f"{_ROCM_MULTIARCH_TORCH_VERSION}+{_ROCM_MULTIARCH_TAG}"
_PACK_DOWNLOAD_TRIES = 3
# Deliberately no gfx1033: it is in _ROCM_MISCOMPUTING_GFX.
_WINDOWS_MULTIARCH_GFX: "frozenset[str]" = frozenset(
    {
        "gfx1010",
        "gfx1011",
        "gfx1012",
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1034",
        "gfx1035",
        "gfx1036",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1200",
        "gfx1201",
    }
)
_ROCM_WINDOWS_FAMILY_INDEX_DEFAULT = "https://repo.amd.com/rocm/whl"


def _bare_gfx(gfx_arch: "str | None") -> str:
    return (gfx_arch or "").strip().lower().split(":")[0]


def _is_windows_multiarch_gfx(gfx_arch: "str | None") -> bool:
    return _bare_gfx(gfx_arch) in _WINDOWS_MULTIARCH_GFX


def _windows_family_mirror_pinned() -> bool:
    if os.environ.get("UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR"):
        return False
    if os.environ.get("UNSLOTH_ROCM_WINDOWS_MIRROR"):
        return True
    return _ROCM_WINDOWS_INDEX_BASE.rstrip("/") != _ROCM_WINDOWS_FAMILY_INDEX_DEFAULT


def _windows_routes_multiarch(gfx_arch: "str | None") -> bool:
    if not _is_windows_multiarch_gfx(gfx_arch):
        return False
    if _bare_gfx(gfx_arch) in _GFX_TO_AMD_INDEX_ARCH and _windows_family_mirror_pinned():
        return False
    return True


def _multiarch_device_pack_installed(gfx_arch: "str | None") -> bool:
    try:
        from importlib import metadata
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        gfx = _bare_gfx(gfx_arch)
        extra = f"device-{gfx}"
        for package in ("torch", "torchvision"):
            root = metadata.distribution(package)
            pending = [(root, extra)]
            visited = set()
            found_leaf = False
            while pending:
                dist, selected_extra = pending.pop()
                key = (canonicalize_name(dist.metadata["Name"]), selected_extra)
                if key in visited:
                    continue
                visited.add(key)
                for raw in dist.requires or ():
                    req = Requirement(raw)
                    name = canonicalize_name(req.name)
                    if not name.startswith(("amd-torch-device-", "amd-torchvision-device-")):
                        continue
                    if req.marker is not None and not req.marker.evaluate(
                        {"extra": selected_extra}
                    ):
                        continue
                    child = metadata.distribution(name)
                    if not req.specifier.contains(child.version, prereleases = True):
                        return False
                    found_leaf |= name == f"amd-{package}-device-{gfx}"
                    pending.append((child, ""))
                    pending.extend((child, e) for e in req.extras)
            if not found_leaf:
                return False
        return True
    except Exception:
        return False


def _windows_multiarch_torch_pkg_specs(gfx_arch: str) -> tuple[str, str, str]:
    gfx = _bare_gfx(gfx_arch)
    return (
        f"torch[device-{gfx}]=={_ROCM_MULTIARCH_TORCH_VERSION}+{_ROCM_MULTIARCH_TAG}",
        f"torchvision[device-{gfx}]=={_ROCM_MULTIARCH_TORCHVISION_VERSION}+{_ROCM_MULTIARCH_TAG}",
        f"torchaudio=={_ROCM_MULTIARCH_TORCHAUDIO_VERSION}+{_ROCM_MULTIARCH_TAG}",
    )


def _index_is_multiarch(index_url: "str | None") -> bool:
    if not index_url:
        return False

    def _path(u: str) -> str:
        return re.split(r"[?#]", u, maxsplit = 1)[0].rstrip("/")

    _p = _path(index_url)
    return _p == _path(_ROCM_WINDOWS_MULTIARCH_INDEX_BASE) or _p.endswith("/whl-multi-arch")


def _windows_rocm_torch_pkg_specs_for(
    index_url: "str | None", gfx_arch: "str | None"
) -> tuple[str, str, str]:
    if _index_is_multiarch(index_url):
        return _windows_multiarch_torch_pkg_specs(gfx_arch)
    return _WINDOWS_ROCM_TORCH_PKG_SPECS.get(
        _bare_gfx(gfx_arch), ("torch", "torchvision", "torchaudio")
    )


def _windows_rocm_torch_pkg_specs(gfx_arch: "str | None") -> tuple[str, str, str]:
    return _windows_rocm_torch_pkg_specs_for(_windows_rocm_index_url(gfx_arch), gfx_arch)


_ROCM_ARCH_INDEX_TORCH_PKG_SPEC: tuple[str, str, str] = (
    "torch>=2.4,<2.12.0",
    "torchvision>=0.19,<0.27.0",
    "torchaudio>=2.4,<2.12.0",
)

_PYTORCH_WHL_BASE = (
    os.environ.get("UNSLOTH_PYTORCH_MIRROR") or "https://download.pytorch.org/whl"
).rstrip("/")


def _strip_index_url_credentials(url: str) -> str:
    """Userinfo, query and fragment may hold secrets; must match install.sh, setup.ps1, install.ps1."""
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url
    rest = rest.split("?", 1)[0].split("#", 1)[0]
    authority, slash, tail = rest.partition("/")
    host = authority.rpartition("@")[2]
    return f"{scheme}://{host}{slash}{tail}"


_URL_USERINFO_RE = re.compile(r"(https?://)[^/@\s`]+@")
_URL_QUERY_VALUE_RE = re.compile(r"([?&][^=\s&`]+)=[^&#\s`]+")
_URL_FRAGMENT_RE = re.compile(r"(https?://[^\s`#]+)#[^\s`]+")


def _redact_install_output(output: "bytes | str") -> str:
    """Must match install.sh, setup.ps1 and install.ps1 redaction."""
    text = output.decode(errors = "replace") if isinstance(output, bytes) else output
    text = _URL_USERINFO_RE.sub(r"\1<redacted>@", text)
    text = _URL_QUERY_VALUE_RE.sub(r"\1=<redacted>", text)
    return _URL_FRAGMENT_RE.sub(r"\1#<redacted>", text)


def _trim_index_path_slashes(url: str) -> str:
    """Trim only the path, as a token may end in "/"; match install.sh, setup.ps1, install.ps1."""
    value = url.strip()
    match = re.fullmatch(r"([^?#]*)([?#].*)?", value)
    if match is None:
        return value.rstrip("/")
    return match.group(1).rstrip("/") + (match.group(2) or "")


def _torch_index_leaf(url: str) -> str:
    """Classification only. Match install.sh, setup.ps1, install.ps1."""
    path = url.split("?", 1)[0].split("#", 1)[0]
    return path.rstrip("/").rsplit("/", 1)[-1].lower()


_CUDA_TORCH_PKG_SPEC: tuple[str, str, str] = (
    "torch>=2.4,<2.12.0",
    "torchvision>=0.19,<0.27.0",
    "torchaudio>=2.4,<2.12.0",
)

_CPU_TORCH_PKG_SPEC: tuple[str, str, str] = _CUDA_TORCH_PKG_SPEC

# Byte-identical to the non-XPU arm of install.ps1's $_fix*Spec scalars, NOT _CUDA_TORCH_PKG_SPEC.
_TORCH_FLAVOR_REPAIR_PKG_SPEC: tuple[str, str, str] = (
    "torch>=2.4,<2.12.0",
    "torchvision>=0.19,<0.27.0",
    "torchaudio>=2.4,<2.12.0",
)

# Mirrors install.sh and install.ps1's cu130 route.
_CU130_PRESERVE_TORCH_CEILING_MINOR = 15
_CU130_FIRST_TORCH_MINOR = 9

# Mirrors install.sh's _KEPT_TORCH_CEILING: torch 2.15/2.16 are kept, never picked.
_KEPT_TORCH_CEILING_MINOR = 17
_NEWER_CUDA_INDEXES: dict[str, tuple[int, tuple[str, str, str]]] = {
    "cu132": (12, ("torch>=2.14.1,<2.15.0", "torchvision>=0.29.0,<0.30.0", "torchaudio==2.11.*")),
    "cu134": (15, ("torch>=2.15.0,<2.17.0", "torchvision>=0.29.2,<0.30.0", "torchaudio==2.11.*")),
}


def _torchvision_spec_for(minor: int) -> str:
    return "torchvision>=0.29.2,<0.30.0" if minor >= 15 else f"torchvision==0.{minor + 15}.*"


def _keeps_newer_cuda13_torch(version: str, expected: str) -> bool:
    match = re.fullmatch(r"2\.(\d+)\.\d+\+cu13\d", version)
    return (
        match is not None
        and 15 <= int(match[1]) < _KEPT_TORCH_CEILING_MINOR
        and re.fullmatch(r"cu13\d", expected) is not None
        and _explicit_torch_index_family() is None
    )


def _cu130_first_torch_minor() -> int:
    """cu130 has no aarch64 torchvision 0.24 / torchaudio 2.9."""
    if sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64"):
        return 10
    return _CU130_FIRST_TORCH_MINOR


def _is_cu130_route_machine() -> bool:
    machine = platform.machine().lower()
    if sys.platform.startswith("linux"):
        return machine in ("x86_64", "amd64", "aarch64", "arm64")
    if machine not in ("x86_64", "amd64"):
        return False
    return sys.platform == "win32" and not _is_windows_arm64()


def _is_cu130_torch213_route(index_url: str | None) -> bool:
    return (
        bool(index_url)
        and _torch_index_leaf(index_url) == "cu130"
        and _is_cu130_route_machine()
        and sys.version_info[:2] == (3, 13)
    )


def _resident_torch_release() -> str | None:
    try:
        from importlib.metadata import version as _dist_version
        release = _dist_version("torch").split("+", 1)[0]
    except Exception:
        return None
    return release if re.fullmatch(r"2\.\d+\.\d+", release) else None


def _cuda_repair_torch_specs(
    index_url: str | None, default: tuple[str, str, str]
) -> tuple[str, str, str]:
    """Only keeps a resident torch 2.13, never picks it (install.sh)."""
    release = _resident_torch_release()
    newer = _NEWER_CUDA_INDEXES.get(_torch_index_leaf(index_url)) if index_url else None
    if newer is not None and _is_cu130_route_machine():
        first, specs = newer
        minor = int(release.split(".")[1]) if release else 0
        if first <= minor < _KEPT_TORCH_CEILING_MINOR:
            return (f"torch=={release}", _torchvision_spec_for(minor), "torchaudio==2.11.*")
        return specs
    if not _is_cu130_torch213_route(index_url):
        return default
    if release is not None:
        minor = int(release.split(".")[1])
        if _cu130_first_torch_minor() <= minor < _CU130_PRESERVE_TORCH_CEILING_MINOR:
            # torchaudio 2.11 is the last release (stable ABI): newer minors pair with it.
            audio_minor = min(minor, 11)
            return (
                f"torch=={release}",
                _torchvision_spec_for(minor),
                f"torchaudio==2.{audio_minor}.*",
            )
    return default


def _resident_torch_trio_pins() -> list[str]:
    from importlib.metadata import PackageNotFoundError, version as _dist_version

    pins = []
    for name in ("torch", "torchvision", "torchaudio"):
        try:
            pins.append(f"{name}=={_dist_version(name)}")
        except PackageNotFoundError:
            pass
    return pins


_OVERRIDE_INCLUDE = re.compile(r"^(\s*(?:-r|-c|--requirement|--constraint)(?:\s+|=))(\S+)(.*)$")
_TORCH_TRIO_LINE = re.compile(r"^\s*torch(vision|audio)?([\s<>=!~;@\[]|$)", re.IGNORECASE)
_TORCH_FREEZE_ACTIVE = False


def _restrict_to_current_user(path: str) -> bool:
    if sys.platform != "win32":
        return True
    try:
        who = subprocess.run(
            ["whoami", "/user", "/fo", "csv", "/nh"], capture_output = True, text = True, timeout = 30
        )
        sid = who.stdout.strip().rsplit(",", 1)[-1].strip().strip('"')
        if who.returncode != 0 or not sid.startswith("S-"):
            return False
        granted = subprocess.run(
            ["icacls", path, "/inheritance:r", "/grant:r", f"*{sid}:F"],
            capture_output = True,
            timeout = 30,
        )
        return granted.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _write_space_free_override(text: str) -> tuple[str, str | None]:
    """User-private: inherited override lines can hold authenticated URLs."""
    if sys.platform == "win32":
        candidates = [None, sys.prefix]
    else:
        candidates = [None, "/tmp", "/var/tmp", sys.prefix]
    for directory in candidates:
        if directory is not None and (
            any(ch.isspace() for ch in directory) or not os.path.isdir(directory)
        ):
            continue
        try:
            fd, name = tempfile.mkstemp(
                prefix = "unsloth-torch-overrides-", suffix = ".txt", dir = directory
            )
        except OSError:
            continue
        # Restrict before writing, like install.ps1.
        if not _restrict_to_current_user(name):
            os.close(fd)
            Path(name).unlink(missing_ok = True)
            continue
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            handle.write(text)
        safe = _uv_safe_path(name)
        if not any(ch.isspace() for ch in safe):
            return name, safe
        Path(name).unlink(missing_ok = True)
    return "", None


def _own_triton_override() -> "list[str]":
    """torch for ROCm and XPU brings triton under a name of its own, so PyPI's, which unsloth asks for, would only be
    downloaded for _ensure_xpu_triton to swap it back. Twin of install.sh's _build_unsloth_torch_overrides."""
    if not IS_LINUX:
        return []
    try:
        rows = importlib.metadata.requires("torch") or []
    except importlib.metadata.PackageNotFoundError:
        return []
    names = {re.match(r"[A-Za-z0-9._-]*", row)[0].lower() for row in rows} - {"triton"}
    if any("triton" in name and _installed_distribution_version(name) for name in names):
        return ["triton; sys_platform == 'never'"]
    return []


_PYPI_TRITON_LEFT_OUT = False


def _restore_pypi_triton() -> None:
    """The core update left it out for a torch that this pass then replaced, as after a move to an NVIDIA card."""
    if (
        not _PYPI_TRITON_LEFT_OUT
        or _own_triton_override()
        or _installed_distribution_version("triton")
    ):
        return
    rows = importlib.metadata.requires("torch") or []
    spec = next(
        (row.partition(";")[0].strip() for row in rows if re.match(r"triton\b", row)), "triton"
    )
    pip_install("Installing triton", "--no-cache-dir", "--no-deps", spec)


class _FreezeNewTorchForCoreUpdate:
    def __enter__(self):
        self._path = None
        self._previous = os.environ.get("UV_OVERRIDE")
        release = _resident_torch_release()
        pins: list[str] = []
        if release is not None and (
            (
                (
                    sys.platform.startswith("linux")
                    or (sys.platform == "win32" and not _is_win_arm64_interpreter())
                )
                and int(release.split(".")[1]) >= 13
            )
            or (sys.platform == "darwin" and platform.machine() == "arm64")
        ):
            pins = _resident_torch_trio_pins()
        own_triton = _own_triton_override()
        lines = pins + own_triton
        if not lines:
            return self
        # uv stacks overrides: merge inherited files without their trio entries.
        for inherited in (self._previous or "").split():
            try:
                text = Path(inherited).read_text(encoding = "utf-8")
            except OSError:
                continue
            base = Path(inherited).parent
            for line in text.splitlines():
                if pins and _TORCH_TRIO_LINE.match(line):
                    continue
                include = _OVERRIDE_INCLUDE.match(line)
                if include and "://" not in include[2] and not os.path.isabs(include[2]):
                    line = f"{include[1]}{(base / include[2]).resolve()}{include[3]}"
                lines.append(line)
        name, safe = _write_space_free_override("\n".join(lines) + "\n")
        if safe is None:
            # uv splits UV_OVERRIDE on whitespace; spaced paths abort on Linux, keeping torch.
            if sys.platform == "win32" or not pins:
                return self
            _step(
                "error",
                "no writable directory without spaces for the torch freeze; set TMPDIR to one",
                _red,
            )
            raise SystemExit(1)
        self._path = Path(name)
        os.environ["UV_OVERRIDE"] = safe
        global _TORCH_FREEZE_ACTIVE, _PYPI_TRITON_LEFT_OUT
        _TORCH_FREEZE_ACTIVE = bool(pins)
        _PYPI_TRITON_LEFT_OUT = bool(own_triton)
        return self

    def __exit__(self, *exc):
        global _TORCH_FREEZE_ACTIVE
        _TORCH_FREEZE_ACTIVE = False
        if self._path is not None:
            if self._previous is None:
                os.environ.pop("UV_OVERRIDE", None)
            else:
                os.environ["UV_OVERRIDE"] = self._previous
            self._path.unlink(missing_ok = True)
        return False


# torchao must match torch/CUDA: use the resident accelerator index, not PyPI.
_TORCHAO_DEFAULT_SPEC = "torchao==0.15.0"
_TORCHAO_TORCH_25_SPEC = "torchao==0.14.0"
_TORCHAO_TORCH_29_SPEC = "torchao==0.15.0"
_TORCHAO_TORCH_210_SPEC = "torchao==0.16.0"
_TORCHAO_TORCH_210_CUDA13_SPEC = "torchao==0.17.0"
_TORCHAO_TORCH_211_SPEC = "torchao==0.17.0"
_TORCHAO_TORCH_212_PLUS_SPEC = "torchao==0.18.0"
# torch 2.10 cannot load 0.16's CUDA 12 cpp on this major or newer.
_TORCHAO_CUDA13_MIN_MAJOR = 13


def _cuda_major_from_torch_version(torch_version: str) -> int | None:
    local = str(torch_version).split("+", 1)
    if len(local) < 2 or not local[1].startswith("cu"):
        return None
    digits = re.sub(r"[^0-9].*", "", local[1][2:])
    if not digits:
        return None
    return int(digits) // 10


def _select_torchao_spec(torch_version: str | None) -> str:
    if not torch_version:
        return _TORCHAO_DEFAULT_SPEC
    release = str(torch_version).split("+", 1)[0]
    parts = release.split(".")
    try:
        minor_str = re.sub(r"[^0-9].*", "", parts[1]) if len(parts) > 1 else ""
        major, minor = int(parts[0]), int(minor_str)
    except (IndexError, ValueError):
        return _TORCHAO_DEFAULT_SPEC
    if major != 2:
        return _TORCHAO_DEFAULT_SPEC
    if minor >= 12:
        return _TORCHAO_TORCH_212_PLUS_SPEC
    if minor == 11:
        return _TORCHAO_TORCH_211_SPEC
    if minor == 10:
        # torchao 0.16's CUDA 12 cpp crashes on CUDA 13; 0.17 skips its mismatched cpp.
        cuda_major = _cuda_major_from_torch_version(str(torch_version))
        if cuda_major is not None and cuda_major >= _TORCHAO_CUDA13_MIN_MAJOR:
            return _TORCHAO_TORCH_210_CUDA13_SPEC
        return _TORCHAO_TORCH_210_SPEC
    if minor == 9:
        return _TORCHAO_TORCH_29_SPEC
    if minor <= 5:
        return _TORCHAO_TORCH_25_SPEC
    return _TORCHAO_DEFAULT_SPEC


_TORCHCODEC_DEFAULT_SPEC = "torchcodec>=0.10.0,<0.11.0"
_TORCHCODEC_ABI_STABLE_SPEC = "torchcodec>=0.12.0"
# No torch 2.4 row: no torchcodec beats 0.0.3 (#10598).
_TORCHCODEC_TORCH_SPECS: dict[int, str] = {
    12: _TORCHCODEC_ABI_STABLE_SPEC,
    11: "torchcodec>=0.11.0,<0.12.0",
    10: "torchcodec>=0.10.0,<0.11.0",
    9: "torchcodec>=0.8.0,<0.10.0",
    8: "torchcodec>=0.6.0,<0.8.0",
    7: "torchcodec>=0.3.0,<0.6.0",
    6: "torchcodec>=0.2.0,<0.3.0",
    5: "torchcodec>=0.1.0,<0.2.0",
}
_TORCHCODEC_MIN_KNOWN_MINOR = min(_TORCHCODEC_TORCH_SPECS)
_TORCHCODEC_MAX_KNOWN_MINOR = max(_TORCHCODEC_TORCH_SPECS)

_TORCHCODEC_MIN_WHEEL_VERSION = (0, 1, 0)
_TORCHCODEC_MIN_WHEEL_WINDOWS = (0, 7, 0)
_TORCHCODEC_MIN_WHEEL_LINUX_AARCH64 = (0, 13, 0)
_TORCHCODEC_MACOS_14_ONLY_FROM = (0, 12, 0)


def _torchcodec_platform_floor() -> "tuple[int, int, int] | None":
    machine = platform.machine().lower()
    if IS_WINDOWS:
        return _TORCHCODEC_MIN_WHEEL_WINDOWS if machine in {"amd64", "x86_64"} else None
    if IS_LINUX:
        if machine in {"x86_64", "amd64"}:
            return _TORCHCODEC_MIN_WHEEL_VERSION
        if machine in {"aarch64", "arm64"}:
            return _TORCHCODEC_MIN_WHEEL_LINUX_AARCH64
        return None
    if IS_MAC_ARM:
        return _TORCHCODEC_MIN_WHEEL_VERSION
    return None


def _macos_release_major() -> "int | None":
    if not IS_MACOS:
        return None
    try:
        release = platform.mac_ver()[0]
        return int(release.split(".", 1)[0]) if release else None
    except (ValueError, IndexError):
        return None


# The pinned MLX versions have no sdist and no wheel for macOS 13 or Python 3.9 (`uv pip install
# --python-platform aarch64-apple-darwin mlx==0.32.5`). Asked before the install: pip_install
# exits on failure, which would end an install that today just comes up chat-only.
_MLX_MIN_PYTHON = (3, 10)
_MLX_MIN_MACOS_MAJOR = 14


def _mlx_pins_are_installable() -> bool:
    if sys.version_info < _MLX_MIN_PYTHON:
        return False
    return (_macos_release_major() or 0) >= _MLX_MIN_MACOS_MAJOR


# (first release, min Python, max Python) per torchcodec release run, from upstream.
_TORCHCODEC_PYTHON_WINDOWS: "tuple[tuple[tuple[int, int, int], tuple[int, int], tuple[int, int]], ...]" = (
    ((0, 1, 0), (3, 9), (3, 12)),
    ((0, 2, 0), (3, 9), (3, 13)),
    ((0, 8, 0), (3, 10), (3, 13)),
    ((0, 9, 0), (3, 10), (3, 14)),
)


def _torchcodec_python_is_supported(
    floor: "tuple[int, ...]", ceiling: "tuple[int, ...] | None"
) -> bool:
    running = sys.version_info[:2]
    for index, (start, py_min, py_max) in enumerate(_TORCHCODEC_PYTHON_WINDOWS):
        end = (
            _TORCHCODEC_PYTHON_WINDOWS[index + 1][0]
            if index + 1 < len(_TORCHCODEC_PYTHON_WINDOWS)
            else None
        )
        if ceiling is not None and start >= ceiling:
            continue
        if end is not None and end <= floor:
            continue
        if py_min <= running <= py_max:
            return True
    return False


_TORCHCODEC_MIN_ON_TORCH_INDEX = (0, 3, 0)

# Always cpu: audio decodes on CPU, CUDA builds below 0.13 need nvidia-npp, xpu has none.
_TORCHCODEC_INDEX_TAGS = {"xpu": "cpu", **{f"cu{n}": "cpu" for n in range(110, 200)}}


def _pytorch_whl_leaf_url(leaf: str) -> "str | None":
    """Query-auth mirrors take no leaf; --index-url drops pip.conf/netrc auth."""
    if "?" in _PYTORCH_WHL_BASE or "#" in _PYTORCH_WHL_BASE:
        _warn_query_index_unusable(_PYTORCH_WHL_BASE)
        return None
    return f"{_PYTORCH_WHL_BASE}/{leaf}"


_TORCH_ACCELERATOR_TAG_RE = re.compile(r"cpu|cu\d+|xpu|rocm\d+(\.\d+)?")


def _torch_accelerator_index_url(
    torch_version: "str | None", substitutions: "dict[str, str] | None" = None
) -> "str | None":
    """An untagged Linux torch is PyPI's CUDA build, so only a local tag pins."""
    if not torch_version:
        return None
    substitutions = substitutions or {}
    # Checked before the tag: private mirrors rebuild torch without +cuNNN.
    url = os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
    if url:
        return _trim_index_path_slashes(url)
    # Before the tag check: FAMILY=xpu must still substitute; None is final.
    family = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip().strip("/")
    if family:
        return _pytorch_whl_leaf_url(substitutions.get(family.lower(), family))
    local = str(torch_version).partition("+")[2].strip().lower()
    if not _TORCH_ACCELERATOR_TAG_RE.fullmatch(local):
        return None
    return _pytorch_whl_leaf_url(substitutions.get(local, local))


def _torchcodec_index_url(torch_version: "str | None", spec: str = "") -> "str | None":
    local = str(torch_version or "").partition("+")[2].strip().lower()
    if local.startswith("rocm"):
        return None
    if spec:
        _, ceiling = _torchcodec_spec_bounds(spec)
        if ceiling is not None and ceiling <= _TORCHCODEC_MIN_ON_TORCH_INDEX:
            return None
    return _torch_accelerator_index_url(torch_version, _TORCHCODEC_INDEX_TAGS)


def _torchao_index_url(torch_version: "str | None") -> "str | None":
    """download.pytorch.org cuNNN leaves serve torchao for Linux only."""
    url = _torch_accelerator_index_url(torch_version)
    tag = _torch_index_tag(torch_version)
    if IS_WINDOWS and tag and _is_cuda_family_leaf(tag) and url == f"{_PYTORCH_DEFAULT_WHL}/{tag}":
        return None
    return url


def _torch_index_tag(
    torch_version: "str | None", substitutions: "dict[str, str] | None" = None
) -> "str | None":
    """None for an explicit index URL: callers must replace the wheel."""
    if os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip():
        return None
    substitutions = substitutions or {}
    family = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip().strip("/").lower()
    local = family or str(torch_version or "").partition("+")[2].strip().lower()
    return substitutions.get(local, local)


def _torchcodec_index_tag(torch_version: "str | None") -> "str | None":
    return _torch_index_tag(torch_version, _TORCHCODEC_INDEX_TAGS)


def _codec_build_is(want: "str | None", have: str) -> bool:
    tag = have.partition("+")[2].strip().lower()
    return tag == want or (
        want == "cpu" and not tag and _codec_spec_is_satisfied("torchcodec<0.11", have)
    )


def _torchcodec_spec_bounds(spec: str) -> "tuple[tuple[int, ...], tuple[int, ...] | None]":
    def _v(text: str) -> tuple[int, ...]:
        return tuple(int(p) for p in re.findall(r"\d+", text)[:3])

    body = spec.split("torchcodec", 1)[1]
    floor_match = re.search(r">=\s*([0-9.]+)", body)
    ceiling_match = re.search(r"<\s*([0-9.]+)", body)
    floor = _v(floor_match.group(1)) if floor_match else (0,)
    ceiling = _v(ceiling_match.group(1)) if ceiling_match else None
    return floor, ceiling


def _torchcodec_spec_is_installable(spec: str) -> bool:
    host_floor = _torchcodec_platform_floor()
    if host_floor is None:
        return False
    floor, ceiling = _torchcodec_spec_bounds(spec)
    if ceiling is not None and host_floor >= ceiling:
        return False
    if not _torchcodec_python_is_supported(max(floor, host_floor), ceiling):
        return False
    if IS_MAC_ARM and (_macos_release_major() or 0) < 14:
        effective_floor = max(floor, host_floor)
        if effective_floor >= _TORCHCODEC_MACOS_14_ONLY_FROM:
            return False
    return True


def _codec_spec_is_satisfied(spec: str, installed: str) -> bool:
    if not installed:
        return False
    base = installed.partition("+")[0]
    try:
        from packaging.requirements import Requirement
        return Requirement(spec).specifier.contains(base, prereleases = True)
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return False


def _select_torchcodec_spec(torch_version: "str | None") -> "str | None":
    if not torch_version:
        return _TORCHCODEC_DEFAULT_SPEC
    release = str(torch_version).split("+", 1)[0]
    parts = release.split(".")
    try:
        minor_str = re.sub(r"[^0-9].*", "", parts[1]) if len(parts) > 1 else ""
        major, minor = int(parts[0]), int(minor_str)
    except (IndexError, ValueError):
        return _TORCHCODEC_DEFAULT_SPEC
    if major != 2:
        return _TORCHCODEC_DEFAULT_SPEC
    if minor < _TORCHCODEC_MIN_KNOWN_MINOR:
        return None
    # Clamp to the ABI-stable row, never 0.11, locked to torch 2.11.
    minor = min(minor, _TORCHCODEC_MAX_KNOWN_MINOR)
    # Linux ARM64 cpu builds start at 0.13; torch 2.11 loads the later ones too.
    if minor == 11 and IS_LINUX and platform.machine().lower() in {"aarch64", "arm64"}:
        return _TORCHCODEC_ABI_STABLE_SPEC
    return _TORCHCODEC_TORCH_SPECS.get(minor, _TORCHCODEC_DEFAULT_SPEC)


def _ffmpeg_on_loader_path() -> bool:
    """Copy of unsloth/import_fixes.py: the installer cannot import it."""
    import ctypes.util
    import glob
    import os

    dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    # find_library misses versioned-only files (libavcodec.so.61) on LD_LIBRARY_PATH.
    libdirs = [
        d
        for v in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        for d in os.environ.get(v, "").split(os.pathsep)
        if d
    ]
    for name in ("avutil", "avcodec", "avformat", "avdevice", "avfilter", "swscale", "swresample"):
        if ctypes.util.find_library(name):
            continue
        # Windows only: WSL's Linux PATH lists Windows DLLs that cannot load.
        if os.name == "nt" and any(glob.glob(os.path.join(d, name + "-*.dll")) for d in dirs):
            continue
        if os.name != "nt" and any(
            glob.glob(os.path.join(d, "lib" + name + ".so*"))
            or glob.glob(os.path.join(d, "lib" + name + ".*dylib"))
            for d in libdirs
        ):
            continue
        return False
    return True


def _smart_app_control_state() -> int:
    """0 off, 1 on, 2 evaluation"""
    if not IS_WINDOWS:
        return 0
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\CI\Policy"
        ) as key:
            return int(winreg.QueryValueEx(key, "VerifiedAndReputablePolicyState")[0])
    except (ImportError, OSError):
        return 0


def _smart_app_control_on() -> bool:
    return _smart_app_control_state() == 1


def _use_signed_copies() -> None:
    """After each install, before a later step imports a library that Smart App Control can refuse."""
    if not _smart_app_control_on():
        return
    file = Path(__file__).resolve().parents[1] / "unsloth" / "_windows_signed_files.py"
    try:
        subprocess.run(
            [sys.executable, "-I", str(file), sysconfig.get_path("platlib")],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            **_windows_hidden_subprocess_kwargs(),
        )
    except OSError:
        pass


_TERMINAL_COMMANDS = {
    "pip": ("pip", "pip3", f"pip3.{sys.version_info.minor}"),
    "huggingface_hub": ("hf",),
}
_KNOWN_LAUNCHERS = ("cli-arm64.exe", "cli-64.exe", "cli-32.exe")
_LAUNCHER_SCRIPT = r"""#!{python}
import sys
from {entry.module} import {entry.attr}
if __name__ == "__main__":
    sys.argv[0] = sys.argv[0].removeprefix("\\\\?\\").removesuffix("-script.py")
    sys.exit({entry.attr}())
"""


def _launcher_python(scripts: Path) -> str:
    """The launcher reads the #! line in the ANSI code page, Python in UTF-8."""
    python = str(scripts / "python.exe")
    # The launcher resolves a relative one from the folder above the script.
    return f'"{python}"' if python.isascii() else r"Scripts\python.exe"


def _starting_launcher(prefix: Path, launchers: "list[bytes]") -> bytes:
    for launcher in filter(None, launchers):
        code = None
        try:
            with tempfile.TemporaryDirectory(prefix = "launcher-", dir = prefix) as folder:
                probe = Path(folder, "probe.exe")
                probe.write_bytes(launcher)
                Path(folder, "probe-script.py").write_text(
                    f"#!{_launcher_python(prefix / 'Scripts')}\nraise SystemExit(7)\n",
                    encoding = "utf-8",
                )
                # No pipes: after a timeout, Windows would wait for the Python holding them.
                code = subprocess.run(
                    [str(probe)],
                    stdin = subprocess.DEVNULL,
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.DEVNULL,
                    timeout = 120,
                    **_windows_hidden_subprocess_kwargs(),
                ).returncode
        except (OSError, RuntimeError, subprocess.SubprocessError):
            pass
        if code == 7:
            return launcher
    return b""


def _use_known_launchers(prefix: Path) -> int:
    import base64
    import csv
    import hashlib
    import io
    from importlib.metadata import distributions

    site, scripts = prefix / "Lib" / "site-packages", prefix / "Scripts"

    def read(path: Path) -> bytes:
        return path.read_bytes() if path.is_file() else b""

    def replace(target: Path, data: bytes) -> None:
        part = target.with_name(target.name + ".part")
        try:
            part.write_bytes(data)
            os.replace(part, target)
        finally:
            part.unlink(missing_ok = True)

    def row(name: str, data: bytes) -> "list[str]":
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return [f"../../Scripts/{name}", f"sha256={digest}", str(len(data))]

    def known() -> "list[bytes]":
        return [read(site / "setuptools" / name) for name in _KNOWN_LAUNCHERS]

    for held in prefix.glob("launcher-*"):
        shutil.rmtree(held, ignore_errors = True)
    launchers = {
        name: read(scripts / f"{name}.exe") for v in _TERMINAL_COMMANDS.values() for name in v
    }
    if not any(data and data not in known() for data in launchers.values()):
        return 0
    if not any(known()):
        pip_install_try("Installing setuptools", "setuptools", constrain = False)
    ours = known() if platform.machine().lower() == "arm64" else known()[1:]
    launcher = next((data for data in launchers.values() if data and data in ours), b"")
    launcher = launcher or _starting_launcher(prefix, ours)
    done = 0
    for package, (command, *others) in _TERMINAL_COMMANDS.items():
        names = [name for name in (command, *others) if launchers[name] not in (b"", launcher)]
        dist = next(iter(distributions(name = package, path = [str(site)])), None)
        if not (launcher and names and dist):
            continue
        scripted = {f"{name}-script.py": b"" for name in names}
        for entry in dist.entry_points:
            if entry.group == "console_scripts" and entry.name == command:
                script = _LAUNCHER_SCRIPT.format(python = _launcher_python(scripts), entry = entry)
                scripted = dict.fromkeys(scripted, script.encode())
        record = Path(dist.locate_file(f"{package}-{dist.version}.dist-info/RECORD"))
        if not all(scripted.values()) or not record.is_file():
            continue
        files = {**scripted, **{f"{name}.exe": launcher for name in names}}
        rows = list(csv.reader(io.StringIO(record.read_text(encoding = "utf-8"))))
        rows = [r for r in rows if r and r[0].replace("\\", "/").rpartition("/")[2] not in files]
        text = io.StringIO()
        csv.writer(text, lineterminator = "\n").writerows(
            rows + [row(name, data) for name, data in files.items()]
        )
        # RECORD before the launchers: a file larger than its row never counts as damaged.
        for name, data in scripted.items():
            replace(scripts / name, data)
        replace(record, text.getvalue().encode())
        for name in names:
            try:
                replace(scripts / f"{name}.exe", launcher)
                done += 1
            except OSError:
                pass
    return done


def _installed_torchcodec_loads() -> bool:
    code = (
        "import sys; from torchcodec.decoders import AudioDecoder; "
        "core = sys.modules.get('torchcodec._internally_replaced_utils'); "
        "getattr(core, 'load_core_libraries', lambda: None)()"
    )
    try:
        run = subprocess.run(
            [sys.executable, "-c", code],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = 120,
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return True
    return run.returncode == 0


def _torchcodec_blocker() -> "str | None":
    if IS_MACOS:
        return None
    if _smart_app_control_on():
        return "Smart App Control"
    if _ffmpeg_on_loader_path():
        return None
    if _installed_distribution_version("torchcodec") and _installed_torchcodec_loads():
        return None
    return "no FFmpeg"


_TORCH_RUNTIME_PROBE: "tuple[bool, bool, str | None, str, str] | None" = None
_TORCH_RUNTIME_XPU: str = ""
_TORCH_RUNTIME_XPU_CARD: str = ""

_TORCH_PROBE_MARKER = "UNSLOTH_TORCH_PROBE|"

_AMD_FASTPATH_DECISION_MARKER = "UNSLOTH_AMD_FASTPATH|"

# Windows can refuse a library on first load and allow it in a later process.
_TORCH_PROBE_REFUSED_ATTEMPTS = 3
_TORCH_PROBE_REFUSED_DELAY_S = 5.0


def _invalidate_torch_runtime_probe() -> None:
    global _TORCH_RUNTIME_PROBE
    _TORCH_RUNTIME_PROBE = None


def _torch_import_refusal(probe: "subprocess.CompletedProcess[str]") -> "str | None":
    if probe.returncode == 0:
        return None
    reason = code_integrity_block_reason(probe.stderr) or code_integrity_block_reason(
        probe.returncode
    )
    # Windows translates the error text, never its number.
    if reason is None and re.search(r"\[WinError (?:1260|4551)\]", str(probe.stderr)):
        reason = "an Application Control policy blocked one of its files"
    # Only policy refusals count: a failed signature check may be a damaged file, which reinstall fixes.
    return reason if reason and "Control" in reason else None


def _torch_version_py_value(name: str) -> str:
    """Read as text: Windows refused to import torch."""
    try:
        spec = importlib.util.find_spec("torch")
        text = (
            Path(spec.origin).with_name("version.py").read_text(encoding = "utf-8", errors = "replace")
        )
    except Exception:
        return ""
    match = re.search(rf"""^{name}\s*(?::[^=]*)?=\s*['"]([^'"]*)['"]""", text, re.MULTILINE)
    return match.group(1) if match else ""


def _probe_torch_runtime(
    *, ask_xpu_card: bool = False
) -> "tuple[bool, bool, str | None, str, str]":
    """Classify the venv's torch with ONE `import torch` subprocess per install run.

    Returns ``(ran, importable, version, hip, cuda)``:
      ran        -- the subprocess finished; False on OSError/timeout, which is the
                    wedged-GPU-driver case where callers fall back to their on-disk
                    classifiers rather than trusting an absent answer
      importable -- ...and it exited 0, so `import torch` actually works. A False here
                    with `ran` True is the "installed but broken" signal the repair
                    paths use to force a reinstall.
      version    -- torch.__version__ verbatim, or None when no line of ours came back.
                    None is NOT "": an empty __version__ is a broken torch the pins
                    repair, while a missing line means we learned nothing and must leave
                    the venv alone, which is what the per-path probes did on empty stdout.
      hip        -- torch.version.hip  ("" when absent)
      cuda       -- torch.version.cuda ("" when absent)

    The four repair paths run back to back at both repair points, and each used to spawn
    its own `import torch` for these same facts: up to nine interpreter starts per Linux
    update. The real cost was the timeout, not the seconds and hundreds of MB -- each
    probe was bounded at 90s INDEPENDENTLY, so a stalled GPU driver (exactly the host
    these paths exist to rescue) could hang an update for many minutes before the first
    on-disk fallback ran. One probe per repair point bounds that at a single 90s wait.

    A policy refusal is retried in a new process; if it stays refused, the wheel is not broken, so no reinstall.
    """
    global _TORCH_RUNTIME_PROBE, _TORCH_RUNTIME_XPU, _TORCH_RUNTIME_XPU_CARD
    if _TORCH_RUNTIME_PROBE is not None:
        return _TORCH_RUNTIME_PROBE
    card = "str(torch.xpu.is_available()) if x else ''" if ask_xpu_card else "''"
    try:
        for attempt in range(_TORCH_PROBE_REFUSED_ATTEMPTS):
            if attempt:
                time.sleep(_TORCH_PROBE_REFUSED_DELAY_S)
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import torch; "
                        "v = getattr(torch, '__version__', '') or ''; "
                        # torch.version may be missing; using it directly would force a reinstall.
                        "_v = getattr(torch, 'version', None); "
                        "h = getattr(_v, 'hip', '') or ''; "
                        "c = getattr(_v, 'cuda', '') or ''; "
                        "x = getattr(_v, 'xpu', '') or ''; "
                        f"d = {card}; "
                        f"print('{_TORCH_PROBE_MARKER}' + '|'.join((v, h, c, x, d)))"
                    ),
                ],
                stdout = subprocess.PIPE,
                stderr = subprocess.PIPE,
                text = True,
                errors = "replace",
                timeout = 90,
                **_windows_hidden_subprocess_kwargs(),
            )
            refusal = _torch_import_refusal(probe)
            if refusal is None:
                break
    except (OSError, subprocess.TimeoutExpired):
        _TORCH_RUNTIME_PROBE = (False, False, None, "", "")
        return _TORCH_RUNTIME_PROBE
    _marked = [
        line.strip()
        for line in (probe.stdout or "").splitlines()
        if line.strip().startswith(_TORCH_PROBE_MARKER)
    ]
    version: "str | None" = None
    hip = cuda = ""
    if refusal is not None:
        _safe_print(
            f"   [WARN] PyTorch did not import: {refusal}. Keeping the installed build; "
            "Windows can allow the file on a later try."
        )
        _TORCH_RUNTIME_XPU = _torch_version_py_value("xpu")
        _TORCH_RUNTIME_PROBE = (
            True,
            True,
            _installed_torch_version_label() or None,
            _torch_hip_version_on_disk(),
            _torch_version_py_value("cuda"),
        )
        return _TORCH_RUNTIME_PROBE
    if _marked:
        _fields = _marked[-1][len(_TORCH_PROBE_MARKER) :].split("|")
        version, hip, cuda = (_fields + ["", "", ""])[:3]
        _TORCH_RUNTIME_XPU, _TORCH_RUNTIME_XPU_CARD = (_fields + [""] * 5)[3:5]
    _TORCH_RUNTIME_PROBE = (True, probe.returncode == 0, version, hip, cuda)
    return _TORCH_RUNTIME_PROBE


def _probe_installed_torch_version() -> str | None:
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not _ran or not _importable:
        return None
    return _version or None


def _installed_distribution_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version(name)
    except (PackageNotFoundError, ValueError):
        return None


def _exact_distribution_spec_is_installed(spec: str) -> bool:
    """True if a name==version pin already matches."""
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s]+)", spec)
    if match is None:
        return False
    installed = _installed_distribution_version(match.group(1))
    return installed is not None and installed == match.group(2)


def _pin_needs_reinstall(spec: str, want_tag: "str | None" = "") -> bool:
    """want_tag: pin's local tag; "" default index, None opaque mirror (always reinstall)."""
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s]+)", spec)
    if match is None:
        return False
    installed = _installed_distribution_version(match.group(1))
    if installed is None:
        return True
    if installed.partition("+")[0] != match.group(2).partition("+")[0]:
        return True
    return installed.partition("+")[2].strip().lower() != want_tag


def _installed_torch_is_windows_rocm() -> bool:
    """Return True when the target venv currently has a Windows ROCm torch build.

    This is a belt-and-suspenders guard for the torchao override step: if the
    earlier ROCm install path failed to set _rocm_windows_torch_installed but the
    venv already contains a ROCm torch wheel, torchao still comes from PyPI.
    """
    if not IS_WINDOWS:
        return False
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not _ran or not _importable:
        return False
    _ver = (_version or "").lower()
    return bool(_hip) or "rocm" in _ver or "rocmsdk" in _ver


# constraints.txt's anyio<4.14 cap (#6483) does not touch a pre-cap install stuck at 4.14+.
_ANYIO_BAD_FLOOR = (4, 14)


def _installed_version(package: str) -> tuple[int, int] | None:
    try:
        from importlib.metadata import version as _pkg_version
        raw = _pkg_version(package)
    except Exception:
        return None
    parts = raw.split(".")
    try:
        major = int(parts[0])
        minor = int(re.sub(r"[^0-9].*", "", parts[1])) if len(parts) > 1 else 0
    except (IndexError, ValueError):
        return None
    return (major, minor)


def _repair_bad_anyio() -> None:
    installed = _installed_version("anyio")
    if installed is None or installed < _ANYIO_BAD_FLOOR:
        return
    _note(f"anyio {installed[0]}.{installed[1]} found -- reinstalling anyio<4.14...")
    pip_install(
        "Repairing anyio version",
        "--no-cache-dir",
        "--force-reinstall",
        "anyio<4.14.0",
        constrain = False,
    )


# install.ps1 installs accelerate without -c, missing the cap.
_ACCELERATE_BAD_FLOOR = (1, 15)


def _repair_bad_accelerate() -> None:
    if not IS_WINDOWS:
        return
    installed = _installed_version("accelerate")
    if installed is None or installed < _ACCELERATE_BAD_FLOOR:
        return
    _note(f"accelerate {installed[0]}.{installed[1]} found -- reinstalling accelerate<1.15...")
    # --no-deps: a with-deps reinstall replaces the ROCm torch.
    if not pip_install_try(
        "Repairing accelerate version",
        "--no-cache-dir",
        "--no-deps",
        "accelerate<1.15.0",
        constrain = False,
    ):
        _note(
            "could not install accelerate<1.15 -- training on a Windows AMD GPU will fail "
            "at trainer start until it is downgraded (huggingface/accelerate#4249)",
            _red,
        )


# Not trimmed: could eat a base64 query token's trailing "/".
_ROCM_WINDOWS_INDEX_BASE = (
    os.environ.get("UNSLOTH_ROCM_WINDOWS_MIRROR") or "https://repo.amd.com/rocm/whl"
)

_GFX_TO_AMD_INDEX_ARCH: dict[str, str] = {
    "gfx1201": "gfx120X-all",
    "gfx1200": "gfx120X-all",
    "gfx1151": "gfx1151",
    "gfx1150": "gfx1150",
    "gfx1152": "gfx1152",
    "gfx1103": "gfx110X-all",
    "gfx1102": "gfx110X-all",
    "gfx1101": "gfx110X-all",
    "gfx1100": "gfx110X-all",
    "gfx1036": "gfx103X-all",
    "gfx1035": "gfx103X-all",
    "gfx1034": "gfx103X-all",
    "gfx1033": "gfx103X-all",
    "gfx1032": "gfx103X-all",
    "gfx1031": "gfx103X-all",
    "gfx1030": "gfx103X-all",
    "gfx90a": "gfx90a",
    "gfx908": "gfx908",
}

# These install ROCm wheels but miscompute; keep CPU torch (as install.sh).
_ROCM_MISCOMPUTING_GFX: "frozenset[str]" = frozenset({"gfx1033"})

_BNB_MOVING_RELEASE = "/releases/download/continuous-release"
# <=0.49.2 NaNs on AMD 4-bit; 0.50.2 first has rocm715. Sync pyproject amd extra, install.sh, Dockerfile.rocm.
_BNB_ROCM_PYPI_FALLBACK = "bitsandbytes>=0.50.2"


# bnb installed by this pass: a second _ensure_rocm_torch() skips the download, still repairs.
_BNB_ROCM_PASS_PROVENANCE: "str | None" = None


def _installed_direct_url(dist_name: str) -> "str | None":
    try:
        from importlib.metadata import distribution
        recorded = distribution(dist_name).read_text("direct_url.json")
    except Exception:  # noqa: BLE001 - absent metadata is a reason to install
        return None
    if not recorded:
        return None
    try:
        payload = json.loads(recorded)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    url = payload.get("url")
    return str(url) if isinstance(url, str) and url else None


def _installed_bnb_provenance() -> "str | None":
    installed = _installed_distribution_version("bitsandbytes")
    if not installed:
        return None
    # Metadata survives a quarantined payload; only a reinstall restores it.
    try:
        if install_manifest.damaged_payload_files("bitsandbytes", limit = 1):
            return None
    except Exception:  # noqa: BLE001 - an environment nobody can scan is not evidence
        return None
    recorded_url = _installed_direct_url("bitsandbytes")
    return f"url:{recorded_url}" if recorded_url else f"version:{installed}"


def _refuse_bnb(reason: str) -> bool:
    if VERBOSE:
        _note(f"bitsandbytes (ROCm): {reason} -- reinstalling")
    return False


def _bnb_rocm_install_is_current() -> bool:
    """Any build at the floor stays, even the user's; only bnb's moving release is replaced."""
    provenance = _installed_bnb_provenance()
    if provenance is None:
        return _refuse_bnb("no usable bitsandbytes on disk")
    if _full_deps_requested():
        return provenance == _BNB_ROCM_PASS_PROVENANCE
    if _BNB_MOVING_RELEASE in provenance:
        return _refuse_bnb("it came from bnb's moving release")
    installed = _installed_distribution_version("bitsandbytes") or ""
    if not _spec_is_satisfied(_BNB_ROCM_PYPI_FALLBACK, installed):
        return _refuse_bnb(f"{installed} does not satisfy {_BNB_ROCM_PYPI_FALLBACK}")
    return True


def _record_bnb_rocm_provenance() -> None:
    global _BNB_ROCM_PASS_PROVENANCE
    _BNB_ROCM_PASS_PROVENANCE = _installed_bnb_provenance()


def _spec_is_satisfied(spec: str, installed: str) -> bool:
    try:
        from packaging.requirements import Requirement
        return Requirement(spec).specifier.contains(installed, prereleases = True)
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return False


def _bnb_rocm_arch_has_binary() -> bool:
    """aarch64 bnb wheels have no ROCm kernels: claim no 4-bit backend."""
    arch = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch) != "aarch64"


def _amd_smi_allowed() -> bool:
    """Never on Windows: amd-smi.exe pops a UAC prompt RunAsInvoker can't stop."""
    return platform.system() != "Windows"


_ROCM_VERSION_PROBE: "tuple[int, int] | None" = None
_ROCM_VERSION_PROBED: bool = False


def _invalidate_rocm_version_probe() -> None:
    global _ROCM_VERSION_PROBE, _ROCM_VERSION_PROBED
    _ROCM_VERSION_PROBE = None
    _ROCM_VERSION_PROBED = False


def _detect_rocm_version() -> tuple[int, int] | None:
    global _ROCM_VERSION_PROBE, _ROCM_VERSION_PROBED
    if not _ROCM_VERSION_PROBED:
        _ROCM_VERSION_PROBE = _detect_rocm_version_uncached()
        _ROCM_VERSION_PROBED = True
    return _ROCM_VERSION_PROBE


def _detect_rocm_version_uncached() -> tuple[int, int] | None:
    readings: list[tuple[str, tuple[int, int]]] = []

    def _record(source: str, major: int, minor: int) -> None:
        readings.append((source, (major, minor)))

    rocm_root = os.environ.get("ROCM_PATH") or "/opt/rocm"
    for path in (
        os.path.join(rocm_root, ".info", "version"),
        os.path.join(rocm_root, "lib", "rocm_version"),
    ):
        try:
            with open(path, encoding = "utf-8") as fh:
                parts = fh.read().strip().split("-")[0].split(".")
            if len(parts) >= 2:
                _record("ROCm version file", int(parts[0]), int(parts[1]))
                break
        except Exception:
            pass

    # amd-smi version prints "ROCm version: X.Y.Z".
    amd_smi = shutil.which("amd-smi") if _amd_smi_allowed() else None
    if amd_smi:
        try:
            result = subprocess.run(
                [amd_smi, "version"],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            )
            if result.returncode == 0:
                m = re.search(r"ROCm version:\s*(\d+)\.(\d+)", result.stdout)
                if m:
                    _record(
                        "amd-smi",
                        int(m.group(1)),
                        int(m.group(2)),
                    )
        except Exception:
            pass

    hipconfig = shutil.which("hipconfig")
    if hipconfig:
        try:
            result = subprocess.run(
                [hipconfig, "--version"],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                timeout = 5,
            )
            if result.returncode == 0:
                raw = result.stdout.decode().strip().split("\n")[0]
                parts = raw.split(".")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].split("-")[0].isdigit():
                    _record(
                        "hipconfig",
                        int(parts[0]),
                        int(parts[1].split("-")[0]),
                    )
        except Exception:
            pass

    # Only "installed" counts: dpkg-query lists removed-not-purged packages too.
    dpkg = shutil.which("dpkg-query")
    if dpkg:
        try:
            result = subprocess.run(
                [
                    dpkg,
                    "-W",
                    "-f=${Package} ${Status} ${Version}\n",
                    "rocm-core",
                    "libhsa-runtime64-1",
                ],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            )
            # If one package is absent, dpkg-query exits nonzero but prints the other.
            _dpkg_readings: "dict[str, list[tuple[int, int]]]" = {"rocm-core": [], "hsa": []}
            for line in result.stdout.splitlines():
                fields = line.split()
                if len(fields) < 5 or fields[3] != "installed":
                    continue
                package, raw = fields[0], fields[4]
                if package not in ("rocm-core", "libhsa-runtime64-1"):
                    continue
                raw = re.sub(r"^\d+:", "", raw)
                m = re.match(r"(\d+)[.-](\d+)", raw)
                if m:
                    _key = "rocm-core" if package == "rocm-core" else "hsa"
                    _dpkg_readings[_key].append((int(m.group(1)), int(m.group(2))))
            if _dpkg_readings["rocm-core"]:
                for _major, _minor in _dpkg_readings["rocm-core"]:
                    _record("dpkg rocm-core", _major, _minor)
            else:
                for _major, _minor in _dpkg_readings["hsa"]:
                    _record("dpkg HSA runtime", _major, _minor)
        except Exception:
            pass

    rpm = shutil.which("rpm")
    if rpm:
        try:
            result = subprocess.run(
                [
                    rpm,
                    "-q",
                    "--qf",
                    "%{VERSION}\n",
                    "rocm-core",
                ],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            )
            if result.returncode == 0 and result.stdout.strip():
                raw = result.stdout.strip()
                m = re.match(r"(\d+)[.-](\d+)", raw)
                if m:
                    _record(
                        "rpm rocm-core",
                        int(m.group(1)),
                        int(m.group(2)),
                    )
        except Exception:
            pass

    # ROCm 10 versions HIP on its own 7.x line, so hipconfig only counts below 10.
    if any(source != "hipconfig" and version[0] >= 10 for source, version in readings):
        readings = [(source, version) for source, version in readings if source != "hipconfig"]

    if not readings:
        return None

    best = max(version for _, version in readings)
    distinct = {version for _, version in readings}

    if len(distinct) > 1:
        details = ", ".join(
            f"{source}=rocm{version[0]}.{version[1]}" for source, version in readings
        )
        _safe_print(
            f"WARNING: ROCm version sources disagree ({details}) -- "
            f"using the highest, rocm{best[0]}.{best[1]}.",
            file = sys.stderr,
        )

    return best


# Integrated GPUs HIP may list first (index 0), excluding Strix gfx1150/1151/1152.
_SHADOWING_INTEGRATED_GFX: "frozenset[str]" = frozenset(
    {
        "gfx90c",
        "gfx1013",
        "gfx1033",
        "gfx1035",
        "gfx1036",
        "gfx1103",
        "gfx1153",
    }
)


def _visible_devices_pinned() -> bool:
    """ "" and "-1" count too: ROCm reads them as no GPU."""
    for _env in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(_env) is not None:
            return True
    return False


def _pick_visible_index(
    num_tokens: int,
    warn: bool = True,
    masks: "tuple[str, ...] | None" = None,
) -> int:
    for _env in masks if masks is not None else _VISIBLE_DEVICE_MASKS:
        _val = os.environ.get(_env)
        if _val is None:
            continue
        _val = _val.strip()
        if _val == "" or _val == "-1":
            return 0
        _first = _val.split(",")[0].strip()
        try:
            _idx = int(_first)
            if 0 <= _idx < num_tokens:
                return _idx
            if warn:
                _safe_print(
                    f"   [WARN] {_env}={_first} is out of range ({num_tokens} GPU(s) "
                    f"detected); defaulting to GPU 0 for arch selection."
                )
        except ValueError:
            if warn:
                _safe_print(
                    f"   [WARN] {_env}={_val} is not a device index; defaulting to "
                    f"GPU 0 for arch selection. Use UNSLOTH_ROCM_GFX_ARCH to choose "
                    f"the arch directly."
                )
        return 0
    return 0


def _hip_sdk_hipinfo() -> str | None:
    """AMD torch wheels' unsigned hipinfo.exe trips Smart App Control; skip ours."""
    _own = [
        os.path.normcase(os.path.abspath(d)) + os.sep
        for d in (sys.prefix, os.path.dirname(sys.executable or ""))
        if d
    ]

    def _sdk(path: str) -> bool:
        return not os.path.normcase(os.path.abspath(path)).startswith(tuple(_own))

    found = shutil.which("hipinfo")
    if found and _sdk(found):
        return found
    if found:
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            entry = entry.strip().strip('"')
            found = shutil.which("hipinfo", path = entry) if entry else None
            if found and _sdk(found):
                return found
    for _env in ("HIP_PATH", "ROCM_PATH"):
        _root = os.environ.get(_env)
        if _root:
            _candidate = os.path.join(_root, "bin", "hipinfo.exe")
            if os.path.isfile(_candidate) and _sdk(_candidate):
                return _candidate
    return None


def _hipinfo_gfx_arches() -> list[str]:
    hipinfo = _hip_sdk_hipinfo()
    if not hipinfo:
        return []
    result = subprocess.run(
        [hipinfo],
        stdout = subprocess.PIPE,
        stderr = subprocess.DEVNULL,
        timeout = 10,
    )
    # Accept partial output when hipinfo crashes (0xC0000005 on some RDNA 4).
    text = result.stdout.decode(errors = "replace")
    return [
        t.split(":")[0].strip().lower()
        for t in re.findall(r"(?im)^\s*gcnArchName\s*:\s*(\S+)", text)
    ]


def _windows_amd_adapter_names() -> "list[str] | None":
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | Where-Object { "
            "$_.Name -match 'AMD|Radeon' } | ForEach-Object { "
            '"$($_.Name)|$($_.ConfigManagerErrorCode)" }',
        ],
        stdout = subprocess.PIPE,
        stderr = subprocess.DEVNULL,
        timeout = 30,
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        return None
    _all_names, _healthy = [], []
    for _line in result.stdout.decode(errors = "replace").splitlines():
        _line = _line.strip()
        if not _line:
            continue
        _nm, _sep, _code = _line.rpartition("|")
        if not _sep:
            _nm, _code = _line, "0"
        _nm = _nm.strip()
        # Refilter by vendor: a non-AMD adapter would shift the mask index.
        if not _nm or not re.search(r"AMD|Radeon", _nm, re.IGNORECASE):
            continue
        _all_names.append(_nm)
        if _code.strip() in ("", "0"):
            _healthy.append(_nm)
    # Else use all adapters: code 45 is routine on muxless laptops.
    return _healthy or _all_names


def _pack_failures_file() -> Path:
    return Path(sys.prefix) / ".unsloth-amd-pack-failures"


def _failed_pack_downloads() -> list[str]:
    try:
        return _pack_failures_file().read_text(encoding = "utf-8").splitlines()
    except (OSError, ValueError):
        return []


def _other_windows_cards_without_packs(gfx_arch: "str | None") -> list[str]:
    """Torch's cuda:0 can be the card without a pack, so check every other card (#27136)."""
    if not _windows_routes_multiarch(gfx_arch):
        return []
    try:
        from importlib import metadata

        # Packs match one torch build: adding ours to another build would replace that torch.
        if metadata.version("torch") != _ROCM_MULTIARCH_BUILD:
            return []
    except Exception:  # noqa: BLE001
        return []
    failed = _failed_pack_downloads()
    try:
        arches = _hipinfo_gfx_arches()
    except Exception:  # noqa: BLE001
        arches = []
    # Unlike hipinfo, WMI ignores a device mask.
    if not arches and not _visible_devices_pinned():
        try:
            arches = [_gfx_arch_from_gpu_name(n) for n in _windows_amd_adapter_names() or ()]
        except Exception:  # noqa: BLE001
            return []
    return [
        arch
        for arch in dict.fromkeys(arches)
        if arch != _bare_gfx(gfx_arch)
        and arch not in _SHADOWING_INTEGRATED_GFX | _STRIX_APU_GFX
        and _is_windows_multiarch_gfx(arch)
        and failed.count(f"{arch} {_ROCM_MULTIARCH_BUILD}") < _PACK_DOWNLOAD_TRIES
        and not _multiarch_device_pack_installed(arch)
    ]


def _install_packs_of_other_windows_cards(gfx_arch: "str | None") -> None:
    for arch in _other_windows_cards_without_packs(gfx_arch):
        if pip_install_try(
            f"ROCm kernels for this PC's other AMD GPU ({arch})",
            "--index-url",
            _windows_rocm_index_url(gfx_arch),
            *_windows_multiarch_torch_pkg_specs(arch)[:2],
            constrain = False,
        ):
            continue
        try:
            with open(_pack_failures_file(), "a", encoding = "utf-8") as fh:
                fh.write(f"{arch} {_ROCM_MULTIARCH_BUILD}\n")
        except OSError:
            pass
        _safe_print(
            f"   Warning: no ROCm kernels for {arch}; PyTorch keeps running on {gfx_arch}. "
            f"'unsloth studio update' tries {_PACK_DOWNLOAD_TRIES} times in all; after that, set "
            f"UNSLOTH_ROCM_GFX_ARCH={arch} to install them."
        )


def _detect_windows_gfx_arch() -> str | None:
    _override = os.environ.get("UNSLOTH_ROCM_GFX_ARCH")
    if _override and _override.strip():
        return _override.strip().lower()

    def _dedup_pick(
        tokens: list[str],
        mask_resolved: bool = False,
        warn: bool = True,
    ) -> "str | None":
        if not tokens:
            return None
        # hipinfo lists only visible GPUs (no re-index); amd-smi and WMI list all.
        _pick = tokens[0 if mask_resolved else _pick_visible_index(len(tokens), warn = warn)]
        _distinct = list(dict.fromkeys(tokens))
        if len(_distinct) < 2 or _visible_devices_pinned():
            if (
                len(_distinct) >= 2
                and _windows_rocm_index_url(_pick) is None
                and any(_windows_rocm_index_url(t) for t in _distinct)
            ):
                _usable = [t for t in _distinct if _windows_rocm_index_url(t)]
                _safe_print(
                    f"   [WARN] the pinned GPU is {_pick}, which has no AMD Windows "
                    f"wheels, so torch will be CPU-only. {', '.join(_usable)} on this "
                    f"host does have wheels -- clear the visible-device mask or point "
                    f"it at that GPU to use it."
                )
            return _pick
        if _pick in _SHADOWING_INTEGRATED_GFX:
            _others = [t for t in tokens if t not in _SHADOWING_INTEGRATED_GFX]
            # Prefer a wheel-backed replacement; a wheel-less card drops the host to CPU.
            _withWheels = [t for t in _others if _windows_rocm_index_url(t) is not None]
            _candidates = _withWheels or (
                [] if _windows_rocm_index_url(_pick) is not None else _others
            )
            if _candidates:
                _other = _candidates[0]
                _other_idx = tokens.index(_other)
                _safe_print(
                    f"   multiple AMD GPUs detected ({', '.join(_distinct)}); "
                    f"installing for {_other} instead of the integrated {_pick}."
                )
                _safe_print(
                    f"   Run 'setx HIP_VISIBLE_DEVICES {_other_idx}' and reopen your "
                    f"terminal so Unsloth uses {_other} at runtime too, not just at "
                    f"install time."
                )
                return _other
        _safe_print(
            f"   multiple AMD GPUs detected ({', '.join(_distinct)}); "
            f"installing for {_pick}. Set HIP_VISIBLE_DEVICES to the GPU index "
            f"you want (then rerun) to install for a different device."
        )
        return _pick

    try:
        _pick = _dedup_pick(_hipinfo_gfx_arches(), mask_resolved = True)
        if _pick:
            return _pick
    except Exception:
        pass

    try:
        _names = _windows_amd_adapter_names()
        if _names is not None:
            _tokens = [_a for _a in map(_gfx_arch_from_gpu_name, _names) if _a]
            # Resolve the mask over the adapter list, not the shorter token list.
            _sel = _pick_visible_index(len(_names)) if _names else 0
            _named = _gfx_arch_from_gpu_name(_names[_sel]) if _names else None
            if not _named and not _visible_devices_pinned() and _tokens:
                _named = _tokens[0]
            # Repick only if all adapters mapped: an unknown one may be discrete.
            _pick = _dedup_pick(_tokens, warn = False) if len(_tokens) == len(_names) else _named
            if _pick:
                _safe_print(f"   gfx arch inferred from GPU name (WMI): {_pick}")
                return _pick
            if _names and not _pick:
                _unsupported = _unsupported_gfx_arch_from_gpu_name(_names[_sel])
                if _unsupported:
                    _pinned = bool(
                        (os.environ.get("UNSLOTH_TORCH_INDEX_URL") or "").strip()
                        or (os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY") or "").strip()
                    )
                    _tail = (
                        "so the torch index you pinned is used as given."
                        if _pinned
                        else (
                            "so torch will be CPU-only. No HIP SDK install and "
                            "no UNSLOTH_ROCM_GFX_ARCH value changes that on this GPU."
                        )
                    )
                    _safe_print(
                        f"   [WARN] '{_names[_sel]}' is {_unsupported}, which Unsloth's ROCm "
                        f"PyTorch wheels do not cover, {_tail}"
                    )
                    # Torch ends here, not llama.cpp: Vulkan drives these cards (ref 8458 ran an RX
                    # 580); use PowerShell syntax, since VAR=value pasted there sets nothing.
                    _safe_print(
                        "   [INFO] GGUF chat can still run on this GPU through Vulkan: set "
                        '$env:UNSLOTH_LLAMA_CPP_BACKEND = "vulkan" and re-run the installer. '
                        "It selects the llama.cpp bundle at install time, so setting it "
                        "afterwards has no effect until you install or update again."
                    )
                else:
                    _safe_print(
                        f"   [WARN] could not map '{_names[_sel]}' to a gfx arch, so torch "
                        f"will be CPU-only. Set UNSLOTH_ROCM_GFX_ARCH to your GPU's arch "
                        f"(e.g. gfx1200) to install AMD wheels."
                    )
    except Exception:
        pass
    return None


# Mirrors setup.ps1's $nameArchTable; order matters, most specific first.
_WIN_GPU_NAME_ARCH_TABLE: "list[tuple[str, str]]" = [
    (r"9070|9080|R9700|R9600D", "gfx1201"),
    (r"9060|RX 9050", "gfx1200"),
    (r"8065S|8060S|8050S|8040S|Strix Halo|Ryzen AI Max|AI Max", "gfx1151"),
    (r"890M|880M|Strix Point|HX 37[05]|AI 9 HX|AI 9 36[05]|Z2 Extreme", "gfx1150"),
    (r"820M|Krackan ?(?:Point ?)?2|AI 5 (?:PRO )?330", "gfx1153"),
    (r"860M|840M|Krackan|AI 7 35[05]|AI 5 34[05]|AI 7 PRO 35", "gfx1152"),
    (r"RX 7900|PRO W7900|PRO W7800", "gfx1100"),
    (r"RX 7800|RX 7700(?!S)|PRO W7700|PRO V710", "gfx1101"),
    (
        r"RX 7600|RX 7700S|RX 7650|PRO W7600|PRO W7500|RX 7400|RX 7300|PRO W7400|Steam Machine",
        "gfx1102",
    ),
    (r"780M|760M|740M|Phoenix|Hawk Point|Z1 Extreme", "gfx1103"),
    # Windows installs one device pack per exact arch, so Navi 23 laptop parts go first.
    (r"RX 6750 GRE 10|RX 6800S|RX 6700S|RX 6650|RX 6600|PRO W6600|PRO W6650", "gfx1032"),
    (r"RX 6850|RX 6800M|RX 6750|RX 6700", "gfx1031"),
    (r"RX 6950|RX 6900|RX 6800|PRO W6800|PRO W6900|PRO V620", "gfx1030"),
    (
        r"6550S|RX 6550|RX 6500|RX 6450|RX 6400|RX 6300|PRO W6400|PRO W6500|PRO W6300",
        "gfx1034",
    ),
    (r"Radeon Pro V520|Radeon Pro 5600M", "gfx1011"),
    (r"RX 5700|RX 5600|Radeon Pro 5600 XT|Radeon Pro 5700|Radeon Pro W5700", "gfx1010"),
    (r"RX 5500|RX 5300|Radeon Pro W5500|Radeon Pro W5300", "gfx1012"),
]


def _gfx_arch_from_gpu_name(name: str) -> "str | None":
    if not name:
        return None
    for _pat, _arch in _WIN_GPU_NAME_ARCH_TABLE:
        if re.search(_pat, name, re.IGNORECASE):
            return _arch
    return None


_UNSUPPORTED_GPU_NAME_ARCH_TABLE: "list[tuple[str, str]]" = [
    (
        r"RX 4[78]0(?!0)|RX 5[789]0(?!0)|Radeon Pro WX 7100|Radeon Pro WX 5100",
        "gfx803",
    ),
]


def _unsupported_gfx_arch_from_gpu_name(name: str) -> "str | None":
    if not name:
        return None
    for _pat, _arch in _UNSUPPORTED_GPU_NAME_ARCH_TABLE:
        if re.search(_pat, name, re.IGNORECASE):
            return _arch
    return None


# Krackan Point 2 names also match gfx1152 patterns, so Linux runtime-less paths test them first.
_LINUX_KRACKAN2_NAME_RE = r"820M|Krackan ?(?:Point ?)?2|AI 5 (?:PRO )?330"


def _linux_amd_gfx_from_cpuinfo() -> "str | None":
    try:
        text = Path("/proc/cpuinfo").read_text(encoding = "utf-8", errors = "replace")
    except (OSError, UnicodeDecodeError):
        return None
    if re.search(r"Ryzen AI Max|Radeon 80[0-9][05]S|Strix Halo", text, re.IGNORECASE):
        return "gfx1151"
    if re.search(r"890M|880M|Strix Point|HX 37[05]|AI 9 HX|AI 9 36[05]", text, re.IGNORECASE):
        return "gfx1150"
    if re.search(_LINUX_KRACKAN2_NAME_RE, text, re.IGNORECASE):
        return "gfx1153"
    if re.search(
        r"860M|840M|Krackan|AI 7 35[05]|AI 5 34[05]|AI 7 PRO 35|AI 5 33", text, re.IGNORECASE
    ):
        return "gfx1152"
    return None


# Memo keyed on lspci path and runner: stubbed subprocess.run calls don't share it.
_LSPCI_MEMO: "tuple | None" = None


def _lspci_nn_stdout() -> "str | None":
    global _LSPCI_MEMO
    lspci = shutil.which("lspci")
    if not lspci:
        return None
    runner = subprocess.run
    if _LSPCI_MEMO is not None and _LSPCI_MEMO[0] == lspci and _LSPCI_MEMO[1] is runner:
        return _LSPCI_MEMO[2]
    try:
        result = runner(
            [lspci, "-nn"],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    _LSPCI_MEMO = (lspci, runner, result.stdout)
    return result.stdout


def _linux_amd_gfx_from_lspci(beside_krackan2: bool = False) -> "str | None":
    """Vendor match is case-sensitive, else ATI matches CorporATIon."""
    stdout = _lspci_nn_stdout()
    if stdout is None:
        return None
    # gfx1153 has no Linux torch wheel, so it is only the fallback to a later covered adapter.
    krackan2 = beside_krackan2
    for line in stdout.splitlines():
        if not re.search(r"VGA compatible controller|3D controller|Display controller", line, re.I):
            continue
        if not re.search(r"AMD|ATI", line):
            continue
        if re.search(_LINUX_KRACKAN2_NAME_RE, line, re.IGNORECASE):
            krackan2 = True
            continue
        arch = _gfx_arch_from_gpu_name(line)
        if arch and not (krackan2 and arch in ("gfx1152", "gfx1153")):
            return arch
    return "gfx1153" if krackan2 and not beside_krackan2 else None


def _is_wsl() -> bool:
    """True on WSL, where the AMD GPU is reached via /dev/dxg (not /dev/kfd)."""
    if os.path.exists("/dev/dxg"):
        return True
    try:
        with open("/proc/version", encoding = "utf-8", errors = "replace") as fh:
            return "microsoft" in fh.read().lower()
    except (OSError, UnicodeDecodeError):
        return False


def _wsl_rocm72_torch_unsafe(installed_ver: str) -> bool:
    """2.12+rocm7.2 on WSL: its bundled librocprofiler-sdk aborts on DXG at the first CUDA call."""
    m = re.match(r"^(\d+)\.(\d+)[^+]*\+rocm7\.2(?!\d)", installed_ver or "")
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (2, 12) and _is_wsl()


def _wsl_rocm_runtime_present() -> bool:
    dirs = ["/opt/rocm/lib", "/opt/rocm/lib64"]
    dirs += glob.glob("/opt/rocm-*/lib") + glob.glob("/opt/rocm-*/lib64")
    return any(
        os.path.exists(os.path.join(d, so))
        for d in dirs
        for so in ("librocdxg.so", "librocdxg.so.1")
    )


def _linux_amd_display_device_present() -> bool:
    try:
        for dev in Path("/sys/bus/pci/devices").iterdir():
            try:
                if (dev / "vendor").read_text(encoding = "utf-8").strip() != "0x1002":
                    continue
                if (dev / "class").read_text(encoding = "utf-8").strip().startswith("0x03"):
                    return True
            except (OSError, UnicodeDecodeError):
                continue
    except OSError:
        pass
    return False


def _infer_linux_amd_gfx_arch() -> "str | None":
    """Infer gfx when ROCm runtime is absent but the host is a known AMD arch (unslothai#7301)."""
    override = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower()
    if override:
        return override
    if _is_wsl():
        # WSL exposes no PCI display device, so /dev/dxg plus librocdxg shows the GPU.
        if not _wsl_rocm_runtime_present():
            return None
    elif not _linux_amd_display_device_present():
        # Require a display device: VMs/containers show the host CPU without its GPU.
        return None
    cpu_gfx = _linux_amd_gfx_from_cpuinfo()
    if cpu_gfx == "gfx1153":
        # gfx1153 has no Linux torch wheel, so an lspci-named discrete AMD card wins.
        return _linux_amd_gfx_from_lspci(beside_krackan2 = True) or cpu_gfx
    if cpu_gfx:
        return cpu_gfx
    return _linux_amd_gfx_from_lspci()


_WARNED_QUERY_INDEX_BASES: "set[str]" = set()


def _warn_query_index_unusable(base: str) -> None:
    if ("?" not in base and "#" not in base) or base in _WARNED_QUERY_INDEX_BASES:
        return
    _WARNED_QUERY_INDEX_BASES.add(base)
    _safe_print(
        "   The wheel index mirror carries its credential in the URL query or fragment. pip\n"
        "   appends the package name to the index URL as text, so the name lands inside\n"
        "   the credential and no package resolves. Put the credential in the URL itself\n"
        "   (https://user:token@host/path/), or in ~/.netrc, instead.\n"
    )


def _index_url_join(base: str, leaf: str) -> str:
    """Insert the leaf before any query or fragment, or a token swallows it."""
    _warn_query_index_unusable(base)
    _cuts = [base.index(_c) for _c in "?#" if _c in base]
    _head, _sep, _tail = (
        (base[: min(_cuts)], base[min(_cuts)], base[min(_cuts) + 1 :]) if _cuts else (base, "", "")
    )
    return f"{_head.rstrip('/')}/{leaf}/{_sep}{_tail}"


def _amd_arch_index_url(gfx_arch: str | None) -> str | None:
    # Drop rocminfo suffixes like :sramecc-; tables key on the bare arch.
    gfx_arch = (gfx_arch or "").strip().split(":")[0] or None
    if IS_WINDOWS:
        return _windows_rocm_index_url(gfx_arch)
    # gfx1033 miscomputes under ROCm (studio/ROCM_RDNA2_APU.md); do not reinstall what install.sh avoids.
    if (gfx_arch or "").lower() in _ROCM_MISCOMPUTING_GFX:
        return None
    arch_family = _GFX_TO_AMD_INDEX_ARCH.get(gfx_arch or "")
    if arch_family is None:
        return None
    mirror = os.environ.get("UNSLOTH_AMD_ROCM_MIRROR")
    if not mirror and gfx_arch in _RX9000_GFX:
        return _RX9000_INDEX_URL
    return _index_url_join(mirror or "https://repo.amd.com/rocm/whl", arch_family)


def _physical_amd_gfx_archs() -> "list[str]":
    """Ignores override and masks; UNSLOTH_ROCM_GFX_ARCH is last so a stale value can't win."""
    _archs = [
        _code.strip().lower().split(":")[0]
        for _code in _detect_amd_gfx_codes(ignore_hsa_override = True, ignore_visible_masks = True)
    ]
    if not _archs:
        _archs = [_code.strip().lower().split(":")[0] for _code in _kfd_gfx_targets()]
    if not _archs:
        _inferred = (_infer_linux_amd_gfx_arch() or "").strip().lower().split(":")[0]
        _archs = [_inferred] if _inferred else []
    if not _archs:
        _env_gfx = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower().split(":")[0]
        _archs = [_env_gfx] if _env_gfx else []
    return _archs


def _miscomputing_arch_host() -> bool:
    """All, not any: a miscomputing iGPU may precede a healthy dGPU (#7776)."""
    if IS_WINDOWS or IS_MACOS:
        return False
    _archs = _physical_amd_gfx_archs()
    return bool(_archs) and all(_arch in _ROCM_MISCOMPUTING_GFX for _arch in _archs)


def _rocm_miscomputing_host() -> bool:
    """A ROCm venv is never demoted elsewhere, so updates would keep the wrong build."""
    if IS_WINDOWS or IS_MACOS:
        return False
    # An unusable pin installed nothing: only a ROCm one may still overrule demotion.
    if _explicit_torch_index_url() is not None or _is_pip_rocm_family_leaf(
        _explicit_torch_index_family() or ""
    ):
        return False
    if "+rocm" not in _installed_torch_label_on_disk():
        return False
    return _miscomputing_arch_host()


def _windows_rocm_index_url(gfx_arch: str | None) -> str | None:
    if _windows_routes_multiarch(gfx_arch):
        _base = _ROCM_WINDOWS_MULTIARCH_INDEX_BASE
        _cut = min([_base.index(_c) for _c in "?#" if _c in _base] or [len(_base)])
        return f"{_base[:_cut].rstrip('/')}/{_base[_cut:]}"
    arch_family = _GFX_TO_AMD_INDEX_ARCH.get(_bare_gfx(gfx_arch))
    if arch_family is None:
        return None
    return _index_url_join(_ROCM_WINDOWS_INDEX_BASE, arch_family)


def _rocm_family_token(text: str) -> "str | None":
    _m = re.search(r"rocm[-_]sdk[-_]libraries[-_]([A-Za-z0-9][A-Za-z0-9._-]*)", text, re.IGNORECASE)
    if not _m:
        return None
    return re.split(r"[=<>!~;,\[\]()\s]", _m.group(1))[0].strip().lower().replace("_", "-")


def _installed_rocm_wheel_family() -> str | None:
    """Reads `rocm` requirements, as orphaned runtimes survive family switches; None: leave alone."""
    try:
        from importlib import metadata
        for _req in metadata.requires("rocm") or []:
            _fam = _rocm_family_token(_req)
            if _fam:
                return _fam
    except Exception:
        pass
    try:
        from importlib import metadata

        _found, _packs = set(), set()
        for _dist in metadata.distributions():
            _name = (_dist.metadata["Name"] or "").strip()
            _fam = _rocm_family_token(_name)
            if _fam:
                _found.add(_fam)
            _pack = re.fullmatch(r"amd[-_]torch[-_]device[-_](gfx[0-9a-f]+)", _name.lower())
            if _pack:
                _packs.add(_pack[1])
        # RX 9000 builds name no family, only two kernel packs; `device-all` has more.
        if not IS_WINDOWS and _packs == _RX9000_GFX:
            return "gfx120x-all"
        if len(_found) == 1:
            return _found.pop()
    except Exception:
        return None
    return None


def _torch_requires_rocm_sdk() -> bool:
    """pip can orphan `rocm` under generic torch; check before a family match skips work."""
    try:
        from importlib import metadata
        for _req in metadata.requires("torch") or []:
            # Match only `rocm`, not rocm-sdk-core or triton-rocm.
            if re.match(r"\s*rocm\s*(?:\[|[=<>!~;,]|$)", _req, re.IGNORECASE):
                return True
    except Exception:
        pass
    return False


# Lets _ensure_rocm_torch drop a fresh generic bnb on gfx906 but keep a source build.
_GFX906_BNB_ABSENT_BEFORE_BASE = False


def _bitsandbytes_installed() -> bool:
    try:
        return (
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import importlib.util, sys; "
                    "sys.exit(0 if importlib.util.find_spec('bitsandbytes') else 1)",
                ],
                capture_output = True,
                timeout = 60,
            ).returncode
            == 0
        )
    except Exception:
        return False


def _rocm_torch_request_from_env() -> "bool | None":
    value = (os.environ.get("UNSLOTH_FORCE_ROCM_TORCH") or "").strip().lower()
    if not value:
        return None
    return value in ("1", "true", "yes", "on")


def _rocm_torch_explicitly_requested() -> bool:
    """UNSLOTH_FORCE_ROCM_TORCH=1 replaces the NVIDIA stack (#10450); pins win; persists until =0."""
    from_env = _rocm_torch_request_from_env()
    if from_env is not None:
        return from_env
    return _RECORDED_ROCM_TORCH_REQUESTED and _TORCH_BACKEND in ("", "rocm")


def _rocm_torch_request_is_recorded_only() -> bool:
    return _rocm_torch_request_from_env() is None and _RECORDED_ROCM_TORCH_REQUESTED


def _sync_rocm_torch_marker() -> None:
    from_env = _rocm_torch_request_from_env()
    if from_env is not None:
        install_manifest.set_rocm_torch_marker(from_env)


def _has_rocm_gpu() -> bool:
    if _has_usable_nvidia_gpu() and not _rocm_torch_explicitly_requested():
        return False
    for cmd, check_fn in (
        # rocminfo: real gfx GPU ids only (gfx000 = CPU agent, "gfx11-generic" = ISA line).
        (
            ["rocminfo"],
            lambda out: bool(re.search(r"gfx[1-9][0-9a-z]{2,3}", out.lower())),
        ),
        (
            ["amd-smi", "list"],
            lambda out: bool(re.search(r"(?im)^gpu\s*[:\[]\s*\d", out)),
        ),
    ):
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        if cmd[0] == "amd-smi" and not _amd_smi_allowed():
            continue
        try:
            result = subprocess.run(
                [exe, *cmd[1:]],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
            )
        except Exception:
            continue
        if result.returncode == 0 and result.stdout.strip():
            if check_fn(result.stdout):
                return True
    # Reject non-AMD vendors: NVIDIA's open kernel module also registers KFD nodes.
    if sys.platform != "win32":
        try:
            kfd_nodes = "/sys/class/kfd/kfd/topology/nodes"
            if os.path.isdir(kfd_nodes):
                for entry in os.listdir(kfd_nodes):
                    gpu_id_path = os.path.join(kfd_nodes, entry, "gpu_id")
                    try:
                        with open(gpu_id_path, encoding = "utf-8") as fh:
                            gpu_id = fh.read().strip()
                    except (OSError, UnicodeDecodeError):
                        continue
                    if not gpu_id or gpu_id == "0":  # gpu_id 0 = CPU node
                        continue
                    props_path = os.path.join(kfd_nodes, entry, "properties")
                    try:
                        with open(props_path, encoding = "utf-8") as fh:
                            props = fh.read()
                    except (OSError, UnicodeDecodeError):
                        continue
                    if not re.search(r"\bvendor_id\s+4098\b", props):
                        continue
                    return True
        except OSError:
            pass
    return False


def _has_usable_nvidia_gpu(*, allow_proc: bool = True) -> bool:
    """Probes nvidia-smi -L first; CUDA_VISIBLE_DEVICES "" or "-1" means unusable."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1"):
        return False

    # A stale nvidia-smi on PATH lists nothing; try every candidate.
    _path_exe = shutil.which("nvidia-smi")
    for _candidate in _nvidia_smi_candidates():
        if _candidate != _path_exe and not os.path.isfile(_candidate):
            continue
        if _nvidia_smi_lists_a_gpu(_candidate):
            return True
    if allow_proc and sys.platform != "win32":
        try:
            gpu_dir = "/proc/driver/nvidia/gpus"
            if os.path.isdir(gpu_dir) and os.listdir(gpu_dir):
                return True
        except OSError:
            pass
    inventory = _nvidia_library_inventory()
    if inventory is None or not inventory.devices:
        return False
    if inventory.source != "nvml" or cvd is None:
        return True
    # NVML rows are physical, so mask here; a MIG UUID stays usable.
    tokens = [t.strip().lower() for t in cvd.split(",") if t.strip()]
    if not all(t.isdigit() or t.startswith("gpu-") for t in tokens):
        return True
    return any(row["index"] in tokens or row["uuid"].lower() in tokens for row in inventory.devices)


_LAST_AMD_GFX_PROBE: "str | None" = None

_LAST_HIP_MASK_RESOLVED = True
_LAST_ROCR_MASK_RESOLVED = True
# Masks resolved but arch ambiguous: "no target" is not a detection miss.
_LAST_GFX_TARGET_AMBIGUOUS = False


def _detect_amd_gfx_codes(
    dedup: bool = True,
    ignore_hsa_override: bool = False,
    ignore_visible_masks: bool = False,
) -> list[str]:
    """Tries rocminfo, amd-smi list / static --asic; use dedup=False to index by ordinal."""
    global _LAST_AMD_GFX_PROBE
    _LAST_AMD_GFX_PROBE = None

    def _extract(text: str) -> list[str]:
        if dedup:
            codes = [f"gfx{c}" for c in re.findall(r"gfx([1-9][0-9a-z]{2,3})", text.lower())]
            return list(dict.fromkeys(codes))
        # One entry per device, else same-arch cards collapse and ordinals shift.
        _sections = re.split(
            r"(?mi)^\s*\*+\s*$\s*agent\s+\d+\s*$|\bagent\s+\d+\b|\bdevice\s*#\s*\d+\b"
            r"|^[ \t]*gpu\s*[:\[]\s*\d+",
            text,
        )
        if len(_sections) > 1:
            _per_device = []
            for _sec in _sections[1:]:
                _m = re.search(r"gfx[1-9][0-9a-z]{2,3}", _sec.lower())
                if _m:
                    _per_device.append(_m.group(0))
            if _per_device:
                return _per_device
        _raw = [f"gfx{c}" for c in re.findall(r"gfx([1-9][0-9a-z]{2,3})", text.lower())]
        return list(dict.fromkeys(_raw))

    probes: list[list[str]] = []
    if shutil.which("rocminfo"):
        probes.append(["rocminfo"])
    if shutil.which("amd-smi") and _amd_smi_allowed():
        probes.append(["amd-smi", "list"])
        probes.append(["amd-smi", "static", "--asic"])
    for cmd in probes:
        _env = None
        _strip = set()
        if ignore_hsa_override:
            _strip.add("HSA_OVERRIDE_GFX_VERSION")
        if ignore_visible_masks:
            _strip.update(("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
        if _strip & set(os.environ):
            _env = {
                k: v
                for k, v in (_env if _env is not None else os.environ).items()
                if k not in _strip
            }
        try:
            result = subprocess.run(
                cmd,
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 15,
                env = _env,
            )
        except Exception:
            continue
        if result.returncode != 0 or not result.stdout.strip():
            continue
        codes = _extract(result.stdout)
        if codes:
            _LAST_AMD_GFX_PROBE = cmd[0]
            return codes
    return []


_HSA_SPOOFABLE_PHYSICAL_GFX: frozenset[str] = frozenset({"gfx1151", "gfx1150", "gfx1152"})


# From torch get_arch_list() on 2.10/2.11 wheels; recheck on raising <2.11.
_GENERIC_ROCM_WHEEL_GFX: frozenset[str] = frozenset(
    {
        "gfx900",
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx942",
        "gfx950",
        "gfx1030",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1150",
        "gfx1151",
        "gfx1200",
        "gfx1201",
    }
)


# Strix APUs defer to a discrete card for torch only; sync with install.sh's _amd_prefer_discrete_gfx.
_STRIX_APU_GFX: "frozenset[str]" = frozenset({"gfx1150", "gfx1151", "gfx1152"})


# gfx906's rocm6.3 route needs it as sole arch, so it must never depose an iGPU.
_MIXED_HOST_UNROUTABLE: "frozenset[str]" = frozenset({"gfx906"})


def _gfx_route_on_host(gfx: "str | None", host_codes: "list[str] | None" = None) -> bool:
    """host_codes must be the unfiltered pre-ROCr list."""
    return _gfx_has_a_wheel_route(gfx) and not (
        gfx in _MIXED_HOST_UNROUTABLE and len(set(host_codes or ())) > 1
    )


def _amd_hardware_is_corroborated() -> bool:
    """Ignores UNSLOTH_ROCM_GFX_ARCH: a stale value must not force AMD over CUDA."""
    if IS_WINDOWS or IS_MACOS:
        return False
    if _has_rocm_gpu() or _kfd_gfx_targets():
        return True
    if _is_wsl():
        # /dev/dxg names no vendor: with usable NVIDIA, require an agent.
        return _wsl_rocm_runtime_present() and not _has_usable_nvidia_gpu()
    return _linux_amd_display_device_present()


_FORCE_IGPU_NOTED = False


def _keep_cuda_for_igpu(target: str) -> bool:
    global _FORCE_IGPU_NOTED
    if target not in _SHADOWING_INTEGRATED_GFX or not _rocm_torch_explicitly_requested():
        return False
    names = ("UNSLOTH_ROCM_GFX_ARCH", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    if any(os.environ.get(name, "").strip() for name in names) or not _has_usable_nvidia_gpu(
        allow_proc = False
    ):
        return False
    if _torch_hip_version_on_disk() or re.search(
        r"\+(rocm|gfx)", _installed_torch_version_label(), re.I
    ):
        return False
    if not _FORCE_IGPU_NOTED:
        _FORCE_IGPU_NOTED = True
        _safe_print(
            f"   UNSLOTH_FORCE_ROCM_TORCH ignored: its AMD target is the integrated GPU {target}, "
            f"so CUDA PyTorch stays for the NVIDIA GPU. Set HIP_VISIBLE_DEVICES to the AMD GPU to "
            f"use (it also has to be set at launch), or UNSLOTH_ROCM_GFX_ARCH={target} for the "
            f"integrated one."
        )
    return True


def _forced_rocm_route_is_viable() -> bool:
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return False
    if not _amd_hardware_is_corroborated():
        return False
    if _miscomputing_arch_host():
        return False
    _inferred = (_infer_linux_amd_gfx_arch() or "").strip().lower().split(":")[0] or None
    _target, _, _, _host_codes = _runtime_gfx_target(_inferred)
    # A declared arch can hide a Van Gogh sibling.
    if (
        (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip()
        and _target is not None
        and any(_gfx in _ROCM_MISCOMPUTING_GFX for _gfx in _physical_amd_gfx_archs())
    ):
        return False
    # Unresolved masks expose no device; check before the target test.
    if not _LAST_HIP_MASK_RESOLVED or not _LAST_ROCR_MASK_RESOLVED or _LAST_GFX_TARGET_AMBIGUOUS:
        return False
    if _target is not None:
        if _target in _ROCM_MISCOMPUTING_GFX or _keep_cuda_for_igpu(_target):
            return False
        _raw_ver = _detect_rocm_version()
        _ver = _raw_ver or (0, 0)
        _declared = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip()
        if _raw_ver is None:
            # An unreadable version is not (0, 0): None changes some arches' answer.
            _torch_ran, _torch_imp, _torch_ver, _, _ = _probe_torch_runtime()
            _installed_ver = (_torch_ver or "").lower() if (_torch_ran and _torch_imp) else ""
            # Already on ROCm: don't let _ensure_cuda_torch overwrite it.
            if "rocm" in _installed_ver or "hip" in _installed_ver:
                return _gfx_route_on_host(_target, _host_codes or [_target])
            if (
                _explicit_rocm_torch_index_url() is None
                and not _inferred
                and not _generic_rocm_wheel_lacks_kernels(_target)
                and not _rocm_torch_family_needs_repair(_target, None, _host_codes or [_target])
                and not _rocm_compat_reroute_pending(_target, (0, 0), _installed_ver)
            ):
                return False
            return _gfx_route_on_host(_target, _host_codes or [_target])
        if (
            _explicit_rocm_torch_index_url() is None
            and _generic_pytorch_rocm_tag(_ver) is None
            and not _generic_rocm_wheel_lacks_kernels(_target, _ver)
            and not (
                _inferred
                and (_declared or not _has_rocm_gpu())
                and _amd_arch_index_url(_inferred) is not None
            )
        ):
            return False
        return _gfx_route_on_host(_target, _host_codes or [_target])
    # No target: a mask exposing no GPU is deliberate; else detection missed, so use inventory.
    if _visible_masks_select_no_gpu():
        return False
    _archs = _physical_amd_gfx_archs()
    return any(_gfx_route_on_host(_gfx, _archs) for _gfx in _archs)


def _gfx_has_a_wheel_route(gfx: "str | None") -> bool:
    return bool(gfx) and (gfx in _GENERIC_ROCM_WHEEL_GFX or gfx in _GFX_TO_AMD_INDEX_ARCH)


# No Linux index here has these kernels (#8529, #11815); sync with install.sh, setup.sh.
_GFX90C_OVERRIDE_HINT = "gfx90c can run ROCm PyTorch's gfx900 kernels: export HSA_OVERRIDE_GFX_VERSION=9.0.0 (also when you start Unsloth Studio) and re-run this installer. Unsloth does not test this."
_LINUX_UNCOVERED_AMD_GFX: "frozenset[str]" = frozenset(
    {"gfx1010", "gfx1011", "gfx1012", "gfx1153", "gfx803", "gfx90c"}
)


def _linux_host_only_uncovered_amd(*arch_lists: "list[str]") -> "str | None":
    """A readable HSA override is judged alone, unless UNSLOTH_ROCM_GFX_ARCH is set."""
    _spoof = _hsa_override_gfx_arch(os.environ.get("HSA_OVERRIDE_GFX_VERSION"))
    if _spoof and not (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip():
        arch_lists = ([_spoof],)
    _archs = list(
        dict.fromkeys(
            (g or "").strip().lower().split(":", 1)[0] for _l in arch_lists for g in (_l or [])
        )
    )
    _archs = [g for g in _archs if g]
    if not _archs or any(g not in _LINUX_UNCOVERED_AMD_GFX for g in _archs):
        return None
    return ", ".join(_archs)


_GENERIC_WHEEL_GFX_MIN_ROCM: "dict[str, tuple[int, int]]" = {
    # gfx950 has no per-arch index; this only steers generic tag choice.
    "gfx950": (7, 0),
    "gfx1150": (7, 0),
    "gfx1151": (7, 0),
    "gfx1102": (6, 3),
    "gfx1200": (6, 4),
    "gfx1201": (6, 4),
}


def _generic_rocm_wheel_lacks_kernels(
    gfx: "str | None", ver: "tuple[int, int] | None" = None
) -> bool:
    if not gfx or gfx not in _GFX_TO_AMD_INDEX_ARCH:
        return False
    if gfx not in _GENERIC_ROCM_WHEEL_GFX:
        return True
    return ver is not None and _generic_tag_lacks_kernels(gfx, ver)


def _generic_tag_lacks_kernels(gfx: "str | None", ver: "tuple[int, int]") -> bool:
    _min = _GENERIC_WHEEL_GFX_MIN_ROCM.get(gfx or "")
    if _min is None:
        return False
    # Keyed on selected tag (6.3.9 -> rocm6.3).
    _tag_key = next((k for k in sorted(_ROCM_TORCH_INDEX, reverse = True) if ver >= k), None)
    return _tag_key is None or _tag_key < _min


def _generic_only_target_below_floor(gfx: "str | None", ver: "tuple[int, int] | None") -> bool:
    """For arches with no per-arch index; an unreadable version answers True."""
    if not gfx or gfx in _GFX_TO_AMD_INDEX_ARCH or gfx not in _GENERIC_WHEEL_GFX_MIN_ROCM:
        return False
    return ver is None or _generic_tag_lacks_kernels(gfx, ver)


def _runtime_gfx_target(
    inferred_linux_gfx: "str | None",
) -> "tuple[str | None, list[str], str | None, list[str]]":
    """Returns (target, arches, spoofed physical arch, pre-ROCr arches)."""
    global _LAST_HIP_MASK_RESOLVED, _LAST_ROCR_MASK_RESOLVED, _LAST_GFX_TARGET_AMBIGUOUS
    _LAST_HIP_MASK_RESOLVED = True
    _LAST_ROCR_MASK_RESOLVED = True
    _LAST_GFX_TARGET_AMBIGUOUS = False
    if _visible_masks_select_no_gpu():
        return None, [], None, []
    _explicit_gfx = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower().split(":", 1)[0]
    if _explicit_gfx:
        _spoofed = _explicit_gfx if _hsa_spoof_contradicts(_explicit_gfx) else None
        if _rocm_torch_explicitly_requested() and _visible_devices_pinned():
            # KFD order is HIP/ROCr order; mask ordinals index unmasked list.
            _mask_devices = _kfd_gfx_targets() or _detect_amd_gfx_codes(
                dedup = False, ignore_visible_masks = True
            )
            if _mask_devices:
                _LAST_ROCR_MASK_RESOLVED = _rocr_layer_mask_names_a_device(len(_mask_devices))
                _LAST_HIP_MASK_RESOLVED = _hip_layer_mask_names_a_device(
                    len(_rocr_visible_subset(_mask_devices)[0])
                )
        return _explicit_gfx, [_explicit_gfx], _spoofed, [_explicit_gfx]
    gfx_devices = _detect_amd_gfx_codes(dedup = False)
    physical_gfx = _hsa_spoofed_physical_gfx(inferred_linux_gfx, gfx_devices)
    if physical_gfx is not None:
        gfx_devices = [physical_gfx]
    if not gfx_devices:
        gfx_devices = _kfd_gfx_targets()
        # ROCr can't alter KFD: one KFD arch contradicting the override proves a spoof.
        if physical_gfx is None and len(set(gfx_devices)) == 1:
            _override_arch = _hsa_override_gfx_arch(os.environ.get("HSA_OVERRIDE_GFX_VERSION"))
            if _override_arch is not None and _override_arch != gfx_devices[0]:
                physical_gfx = gfx_devices[0]
    if not gfx_devices and inferred_linux_gfx:
        # A guessed arch must not absorb an out-of-range ordinal.
        if not (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip() and _pick_visible_index(
            _INDEX_PROBE_LEN, warn = False, masks = _HIP_LAYER_MASKS
        ):
            _safe_print(
                f"   {_first_set_visible_mask()} selects a GPU past the only architecture\n"
                f"   this host could name ({inferred_linux_gfx}, inferred from the product\n"
                f"   name with no ROCm runtime to enumerate devices); which GPU it means\n"
                f"   cannot be read here, so the AMD per-gfx index is left alone.\n"
                f"   Set UNSLOTH_ROCM_GFX_ARCH to the arch you want wheels for.\n"
            )
            # A rejection, not a detection miss: callers must not stand down CUDA.
            _LAST_HIP_MASK_RESOLVED = False
            return None, [], None, []
        gfx_devices = [inferred_linux_gfx]
    # A masked rocminfo can look single-arch: re-probe unmasked.
    _probe_source = _LAST_AMD_GFX_PROBE
    if _probe_source == "rocminfo" and "ROCR_VISIBLE_DEVICES" in os.environ:
        try:
            _unmasked = _detect_amd_gfx_codes(dedup = False, ignore_visible_masks = True)
        except Exception:
            _unmasked = []
        host_codes = list(dict.fromkeys(_unmasked or gfx_devices))
    else:
        host_codes = list(dict.fromkeys(gfx_devices))
    # rocminfo is already ROCr-filtered; amd-smi and KFD are not.
    rocr_applied = _probe_source == "rocminfo" and "ROCR_VISIBLE_DEVICES" in os.environ
    _unlike_adapters = len(set(gfx_devices)) > 1
    if not rocr_applied:
        # amd-smi order isn't HIP/ROCr order, so ordinals can name the wrong card.
        _discovery_ordered = _probe_source == "amd-smi"
        if _discovery_ordered and _unlike_adapters:
            _kfd_ordered = _kfd_gfx_targets()
            if len(_kfd_ordered) == len(gfx_devices):
                gfx_devices = _kfd_ordered
                _unlike_adapters = len(set(gfx_devices)) > 1
                _discovery_ordered = False
        _LAST_ROCR_MASK_RESOLVED = _rocr_layer_mask_names_a_device(len(gfx_devices))
        gfx_devices, _rocr_unresolved = _rocr_visible_subset(gfx_devices)
        if (_rocr_unresolved or _discovery_ordered) and _unlike_adapters:
            _named_gfx = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower()
            if _named_gfx:
                # Named arch leads, or a target missing from the set is never repaired.
                return (
                    _named_gfx,
                    list(dict.fromkeys([_named_gfx, *gfx_devices])),
                    physical_gfx,
                    host_codes,
                )
            _why = (
                "ROCR_VISIBLE_DEVICES names a GPU by UUID"
                if _rocr_unresolved
                else "amd-smi reports GPUs in discovery order, which is not the order the\n"
                "   visible-device masks index,"
            )
            _safe_print(
                f"   {_why} and this host has more than one\n"
                f"   architecture ({', '.join(dict.fromkeys(gfx_devices))}); which one is\n"
                f"   selected cannot be read here, so the AMD per-gfx index is left alone.\n"
                f"   Set UNSLOTH_ROCM_GFX_ARCH to the arch you want wheels for.\n"
            )
            _LAST_GFX_TARGET_AMBIGUOUS = True
            return None, [], None, host_codes
    if gfx_devices:
        _LAST_HIP_MASK_RESOLVED = _hip_layer_mask_names_a_device(len(gfx_devices))
    runtime_gfx = (
        gfx_devices[_pick_visible_index(len(gfx_devices), masks = _HIP_LAYER_MASKS)]
        if gfx_devices
        else None
    )
    # Strix defers to generic wheels only at ROCm 7.13+ (APU breaks below) with no HSA override.
    _strix_rocm = _detect_rocm_version() if runtime_gfx in _STRIX_APU_GFX else None
    _strix_tag = _automatic_generic_pytorch_rocm_tag(_strix_rocm) if _strix_rocm else None
    _strix_first = (
        runtime_gfx in _STRIX_APU_GFX
        and _strix_tag is not None
        and next((k for k, t in _ROCM_TORCH_INDEX.items() if t == _strix_tag), (0, 0))
        >= _ROCM_ARCH_INDEX_FLOOR
        and _hsa_override_gfx_arch(os.environ.get("HSA_OVERRIDE_GFX_VERSION")) is None
    )
    if (runtime_gfx in _SHADOWING_INTEGRATED_GFX or _strix_first) and not _visible_devices_pinned():
        # Don't let an enumerated-first iGPU strand the discrete card (#7776).
        _others = [
            g
            for g in gfx_devices
            if g not in _SHADOWING_INTEGRATED_GFX
            and g not in _MIXED_HOST_UNROUTABLE
            and not (_strix_first and g in _STRIX_APU_GFX)
        ]
        _routable = [g for g in _others if _gfx_has_a_wheel_route(g)]
        _candidates = _routable or ([] if _gfx_has_a_wheel_route(runtime_gfx) else _others)
        _discrete = _candidates[0] if _candidates else None
        if _discrete is not None:
            _safe_print(
                f"   multiple AMD GPUs detected "
                f"({', '.join(dict.fromkeys(gfx_devices))}); installing for {_discrete}\n"
                f"   instead of the integrated {runtime_gfx}. Set HIP_VISIBLE_DEVICES to the\n"
                f"   GPU index you want (then rerun) to install for a different device.\n"
            )
            runtime_gfx = _discrete
    return runtime_gfx, list(dict.fromkeys(gfx_devices)), physical_gfx, host_codes


def _hsa_override_gfx_arch(value: "str | None") -> "str | None":
    """Stepping is hex: 9.0.10 is gfx90a."""
    if not value:
        return None
    # \d and isdigit() accept non-ASCII digits, which install.sh's awk rejects.
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value.strip()):
        return None
    major, minor, step = (int(p) for p in value.strip().split("."))
    if not (0 <= step <= 15) or major <= 0 or minor > 9:
        return None
    return f"gfx{major}{minor}{step:x}"


def _kfd_gfx_targets() -> list[str]:
    """gfx arches of the AMD GPUs the KERNEL sees, from KFD topology sysfs.

    /sys/class/kfd/kfd/topology/nodes/<n>/properties carries gfx_target_version,
    written by amdkfd itself, so it is immune to HSA_OVERRIDE_GFX_VERSION (which
    ROCr applies in userland) and is the ground truth for #7331. Encoding is
    major * 10000 + minor * 100 + stepping, the stepping in hex: 110000 -> gfx1100,
    110501 -> gfx1151, 90010 -> gfx90a.

    CPU nodes carry no gfx_target_version (or 0) and drop out; the vendor_id 4098
    (0x1002) guard mirrors _has_rocm_gpu() and keeps NVIDIA's open-driver KFD nodes
    out. Returns one entry per GPU node, in node order.
    """
    if sys.platform == "win32":
        return []
    nodes_dir = "/sys/class/kfd/kfd/topology/nodes"
    targets: list[str] = []
    try:
        entries = sorted(os.listdir(nodes_dir), key = lambda e: (len(e), e))
    except OSError:
        return []
    for entry in entries:
        try:
            with open(os.path.join(nodes_dir, entry, "properties"), encoding = "utf-8") as fh:
                props = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        if not re.search(r"\bvendor_id\s+4098\b", props):
            continue
        _m = re.search(r"\bgfx_target_version\s+(\d+)\b", props)
        if not _m:
            continue
        raw = int(_m.group(1))
        if raw <= 0:
            continue
        major, minor, step = (raw // 10000) % 100, (raw // 100) % 100, raw % 100
        if major <= 0 or minor > 9 or step > 15:
            continue
        targets.append(f"gfx{major}{minor}{step:x}")
    return targets


def _hsa_spoofed_physical_gfx(
    inferred_gfx: "str | None", gfx_devices: "list[str] | None" = None
) -> "str | None":
    """Override a probe only if KFD or an unspoofed re-probe confirms spoofing (#7331)."""
    global _LAST_AMD_GFX_PROBE

    raw = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    if not raw or not inferred_gfx or inferred_gfx not in _HSA_SPOOFABLE_PHYSICAL_GFX:
        return None
    if gfx_devices is None:
        gfx_devices = _detect_amd_gfx_codes(dedup = False)
    if len(set(gfx_devices)) != 1:
        return None
    probed = gfx_devices[0]
    if probed == inferred_gfx:
        return None
    if _hsa_override_gfx_arch(raw) != probed:
        return None

    _safe_print(
        f"   HSA_OVERRIDE_GFX_VERSION={raw} is set; ROCm reports {probed} but this host's\n"
        f"   product name is {inferred_gfx}. Checking whether the ISA is being spoofed.\n"
    )

    def _confirm(physical: "list[str]", source: str) -> "str | None":
        """A second arch means the spoof collapsed a mixed host: decline."""
        if physical == [inferred_gfx]:
            _safe_print(
                f"   {source} reports {inferred_gfx} -- {probed} is a spoof of the physical arch.\n"
            )
            return inferred_gfx
        _safe_print(
            f"   {source} does not corroborate a spoof "
            f"({physical or 'no answer'}); keeping {probed}.\n"
        )
        return None

    kfd = _kfd_gfx_targets()
    if kfd:
        return _confirm(kfd, "KFD topology sysfs")

    # Re-ask without override or masks so hidden GPUs can veto.
    _saved_probe = _LAST_AMD_GFX_PROBE
    try:
        reprobed = _detect_amd_gfx_codes(
            dedup = False, ignore_hsa_override = True, ignore_visible_masks = True
        )
    except Exception:
        reprobed = []
    finally:
        _LAST_AMD_GFX_PROBE = _saved_probe
    return _confirm(list(dict.fromkeys(reprobed)), "rocminfo with HSA_OVERRIDE_GFX_VERSION unset")


def _hsa_spoof_contradicts(gfx: "str | None") -> bool:
    _override_arch = _hsa_override_gfx_arch(os.environ.get("HSA_OVERRIDE_GFX_VERSION"))
    return bool(gfx) and _override_arch is not None and _override_arch != gfx


def _clear_confirmed_hsa_spoof(physical_gfx: str) -> None:
    """Only for a corroborated spoof when installing native wheels."""
    if os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None) is None:
        return
    _safe_print(
        f"   Clearing HSA_OVERRIDE_GFX_VERSION for the rest of this install: the\n"
        f"   {physical_gfx} wheels carry {physical_gfx} kernels, so the runtime has to\n"
        f"   report the real arch. Remove the export from your shell profile\n"
        f"   (~/.bashrc, ~/.profile) as well, or the next terminal restores it.\n"
    )


_VISIBLE_DEVICE_MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")

_HIP_LAYER_MASKS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")

# Exceeds any device count: no ordinal hits the 0 fallback.
_INDEX_PROBE_LEN = 1 << 20


def _hip_layer_mask_names_a_device(device_count: int) -> bool:
    """Fails closed on unresolvable masks; _pick_visible_index falls back to 0."""
    for _env in _HIP_LAYER_MASKS:
        _val = os.environ.get(_env)
        if _val is None:
            continue
        _val = _val.strip()
        if _val == "" or _val == "-1":
            return False
        _first = _val.split(",")[0].strip()
        try:
            return 0 <= int(_first) < device_count
        except ValueError:
            return False
    return True


def _rocr_layer_mask_names_a_device(device_count: int) -> bool:
    """ROCr stops at an illegal or repeated index; fail closed: this gates CUDA replacement."""
    _raw = (os.environ.get("ROCR_VISIBLE_DEVICES") or "").strip()
    if not _raw:
        return True
    _selected: "set[int]" = set()
    for _tok in _raw.split(","):
        _tok = _tok.strip()
        try:
            _idx = int(_tok)
        except ValueError:
            break
        if not (0 <= _idx < device_count) or _idx in _selected:
            break
        _selected.add(_idx)
    return bool(_selected)


def _rocr_visible_subset(gfx_devices: "list[str]") -> "tuple[list[str], bool]":
    _raw = (os.environ.get("ROCR_VISIBLE_DEVICES") or "").strip()
    if not _raw or not gfx_devices:
        return gfx_devices, False
    _kept: "list[str]" = []
    _seen: "set[int]" = set()
    _unresolved = False
    for _tok in _raw.split(","):
        _tok = _tok.strip()
        try:
            _idx = int(_tok)
        except ValueError:
            _unresolved = True
            continue
        if _idx in _seen or not (0 <= _idx < len(gfx_devices)):
            break
        _seen.add(_idx)
        _kept.append(gfx_devices[_idx])
    # A bad first index keeps the whole list, like _pick_visible_index.
    return (_kept or gfx_devices), _unresolved


def _visible_masks_select_no_gpu() -> bool:
    _hip = "HIP_VISIBLE_DEVICES" if "HIP_VISIBLE_DEVICES" in os.environ else "CUDA_VISIBLE_DEVICES"
    return any(
        (os.environ.get(_mask) or "").strip() in ("", "-1")
        for _mask in ("ROCR_VISIBLE_DEVICES", _hip)
        if _mask in os.environ
    )


def _first_set_visible_mask() -> "str | None":
    for _env in _VISIBLE_DEVICE_MASKS:
        if os.environ.get(_env) is not None:
            return _env
    return None


_rocm_windows_torch_installed: bool = False


def _nvidia_smi_candidates() -> "list[str]":
    candidates = []
    exe = shutil.which("nvidia-smi")
    if exe:
        candidates.append(exe)
    if IS_WINDOWS:
        candidates.extend(
            (
                os.path.join(
                    os.environ.get("ProgramFiles", r"C:\Program Files"),
                    "NVIDIA Corporation",
                    "NVSMI",
                    "nvidia-smi.exe",
                ),
                os.path.join(
                    os.environ.get("SystemRoot", r"C:\Windows"),
                    "System32",
                    "nvidia-smi.exe",
                ),
            )
        )
    else:
        candidates.append("/usr/bin/nvidia-smi")
    return candidates


def _nvidia_smi_lists_a_gpu(exe: str) -> bool:
    """nvidia-smi -L must list a GPU: a stale copy can exit 0 empty."""
    try:
        result = subprocess.run(
            [exe, "-L"],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
        )
    except Exception:
        return False
    return result.returncode == 0 and "GPU " in result.stdout


def _nvidia_smi_usable_candidates() -> "list[str]":
    """PATH result skips isfile, which rejects test doubles or a bare "nvidia-smi" outside the CWD."""
    path_exe = shutil.which("nvidia-smi")
    return [
        candidate
        for candidate in _nvidia_smi_candidates()
        if candidate == path_exe or os.path.isfile(candidate)
    ]


def _nvidia_smi_path() -> "str | None":
    candidates = _nvidia_smi_usable_candidates()
    return candidates[0] if candidates else None


def _nvidia_compute_sms(exe: str) -> "list[int] | None":
    """One unparseable row voids all: no wheel choice from partial readings."""
    try:
        result = subprocess.run(
            [exe, "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    sms: list[int] = []
    for line in result.stdout.splitlines():
        value = line.strip()
        if not value:
            continue
        match = re.fullmatch(r"(\d+)\.(\d+)", value)
        if match is None:
            return None
        sms.append((int(match.group(1)) * 10) + int(match.group(2)))
    return sms or None


# torch 2.11 cu126 spans sm_50-90, no PTX above.
_CU126_SM_RANGE = (50, 90)


def _cuda_family_sm_range(family: str, torch_release: str = "") -> "tuple[int, int] | None":
    """cu128/cu129 have sm_70 only for torch 2.8-2.10; empty torch release means fresh 2.11."""
    if not _is_cuda_family_leaf(family):
        return None
    number = int(family[len("cu") :])
    if number < 124:
        return (37, 90)
    if number < 128:
        return _CU126_SM_RANGE
    if number < 130:
        release = re.match(r"(\d+)\.(\d+)", torch_release)
        if release and (2, 8) <= (int(release.group(1)), int(release.group(2))) < (2, 11):
            return (70, 120)
    return (75, 120)


def _span_covers(span: "tuple[int, int]", sms: "list[int]") -> bool:
    return all(span[0] <= sm <= span[1] for sm in sms)


def _cap_cuda_family_for_pre_turing(
    family: str,
    exe: "str | None",
    sms: "list[int] | None" = None,
) -> str:
    """Every physical GPU counts, so CUDA_VISIBLE_DEVICES is ignored."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return family
    span = _cuda_family_sm_range(family)
    if span is None or (exe is None and sms is None):
        return family
    if span[0] <= _CU126_SM_RANGE[0]:
        return family
    floor = span[0]
    if sms is None:
        sms = _nvidia_compute_sms(exe)
    if not sms or all(sm >= floor for sm in sms):
        return family
    if not _span_covers(_CU126_SM_RANGE, sms):
        _safe_print(
            f"   NVIDIA GPUs below sm_{floor} are present, but no PyTorch 2.11 CUDA "
            f"family covers this mix -- keeping {family}, which cannot use "
            + ",".join(f"sm_{sm}" for sm in sorted(set(sms)) if sm < floor)
            + ". Set UNSLOTH_TORCH_INDEX_FAMILY=cu126 to choose the other way"
        )
        return family
    _safe_print(
        f"   NVIDIA GPUs below sm_{floor} are present -- selecting cu126, because "
        f"PyTorch 2.11's {family} wheels ship no kernels for them"
    )
    return "cu126"


def _torch_family_for_cuda_version(major: int, minor: int) -> str:
    if major >= 13:
        return "cu130"
    if major == 12 and minor >= 8:
        return "cu128"
    if major == 12 and minor >= 6:
        return "cu126"
    if major >= 12:
        return "cu124"
    if major >= 11:
        return "cu118"
    return "cpu"


_TEGRA_RELEASE = "/etc/nv_tegra_release"
_DEVICE_TREE_COMPATIBLE = "/proc/device-tree/compatible"
_TEGRA_WARNED = False


@functools.lru_cache(maxsize = 1)
def _is_tegra() -> bool:
    """Mirrors studio/backend/utils/tegra.py."""
    try:
        if os.path.exists(_TEGRA_RELEASE):
            return True
        with open(_DEVICE_TREE_COMPATIBLE, "rb") as fh:
            return b"nvidia,tegra" in fh.read()
    except OSError:
        return False


def _tegra_cuda_family(family: str, cuda_major: "int | None") -> str:
    """Mirrors install.sh: Jetson before CUDA 13 gets "cpu" (SBSA wheels see no GPU, #4856)."""
    global _TEGRA_WARNED
    if not _is_cuda_family_leaf(family) or (cuda_major is not None and cuda_major >= 13):
        return family
    if not _is_tegra():
        return family
    if not _TEGRA_WARNED:
        _TEGRA_WARNED = True
        _safe_print(
            "   [WARN] NVIDIA Jetson (Tegra) detected: the generic aarch64 CUDA PyTorch wheels do "
            "not run on it, so no CUDA torch is installed or repaired here and training runs on the CPU. "
            "A JetPack torch built for this venv's Python is kept (NVIDIA's own wheels target JetPack's "
            "system Python: https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)."
        )
    return "cpu"


def _detect_cuda_torch_index_family(*, known_only: bool = False) -> str | None:
    """Mirrors install.sh; parses "CUDA Version:" and "CUDA UMD Version:"."""
    _override_url = os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
    if _override_url:
        return _torch_index_leaf(_trim_index_path_slashes(_override_url))
    _override_family = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip()
    if _override_family:
        return _override_family.strip("/")
    # Try all: a stale nvidia-smi gives cu126, which has no Blackwell kernels.
    for exe in _nvidia_smi_usable_candidates():
        if not _nvidia_smi_lists_a_gpu(exe):
            continue
        try:
            result = subprocess.run(
                [exe],
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
            )
        except Exception:
            continue
        if result.returncode != 0:
            continue
        m = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", result.stdout)
        if m is None:
            continue
        tag = _torch_family_for_cuda_version(int(m.group(1)), int(m.group(2)))
        return _tegra_cuda_family(_cap_cuda_family_for_pre_turing(tag, exe), int(m.group(1)))
    inventory = _nvidia_library_inventory()
    if inventory is not None and inventory.cuda_driver_version:
        sms = _inventory_compute_sms(inventory)
        if sms:
            family = _torch_family_for_cuda_version(*inventory.cuda_driver_version)
            return _tegra_cuda_family(
                _cap_cuda_family_for_pre_turing(family, None, sms),
                inventory.cuda_driver_version[0],
            )
    return None if known_only else _tegra_cuda_family("cu126", None)


def _detect_cuda_torch_index_url(*, known_only: bool = False) -> str | None:
    _override_url = os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
    if _override_url:
        return _trim_index_path_slashes(_override_url)
    family = _detect_cuda_torch_index_family(known_only = known_only)
    return None if family is None else _pytorch_whl_leaf_url(family)


def _inventory_compute_sms(inventory) -> "list[int]":
    sms: list[int] = []
    for row in inventory.devices:
        m = re.fullmatch(r"(\d+)\.(\d+)", row.get("compute_cap", ""))
        if m is None:
            return []
        sms.append(int(m.group(1)) * 10 + int(m.group(2)))
    return sms


def _host_compute_sms() -> "list[int] | None":
    smi = _nvidia_smi_path()
    sms = _nvidia_compute_sms(smi) if smi else None
    if sms:
        return sms
    inventory = _nvidia_library_inventory()
    return (_inventory_compute_sms(inventory) or None) if inventory is not None else None


def _driver_cuda_torch_flavor_tag() -> str:
    leaf = _torch_index_leaf(_detect_cuda_torch_index_family() or "")
    return leaf if _is_cuda_family_leaf(leaf) else ""


def _explicit_torch_index_url() -> "str | None":
    url = os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
    if url:
        return _trim_index_path_slashes(url)
    family = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip()
    if family:
        return _pytorch_whl_leaf_url(family.strip("/"))
    return None


def _explicit_torch_index_family() -> "str | None":
    url = os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
    if url:
        return _torch_index_leaf(_trim_index_path_slashes(url))
    # install.sh accepts FAMILY like nightly/cu128, so take the leaf.
    family = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip().strip("/")
    return _torch_index_leaf(family) if family else None


def _explicit_torch_index_is_unusable() -> bool:
    return _explicit_torch_index_family() is not None and _explicit_torch_index_url() is None


def _is_pip_rocm_family_leaf(leaf: str) -> bool:
    """Suffixed leaves (rocm7.2-private) are verbatim pins; mirrors install.sh/setup.ps1."""
    return bool(re.fullmatch(r"rocm\d+(?:\.\d+)?", leaf)) or bool(re.match(r"gfx\d", leaf))


def _explicit_rocm_torch_index_url() -> "str | None":
    url = _explicit_torch_index_url()
    if url is None:
        return None
    return url if _is_pip_rocm_family_leaf(_torch_index_leaf(url)) else None


def _rocm_pin_family_mismatch(pin_url: str, installed_ver: str) -> bool:
    """Mirrors setup.ps1; keep pin-leaf cases in step with _ensure_rocm_torch."""
    leaf = _torch_index_leaf(pin_url)
    _pin_rocm = re.match(r"^rocm(\d+)(?:\.(\d+))?", leaf)
    _pin_major = int(_pin_rocm.group(1)) if _pin_rocm else None
    _pin_ver = (
        (int(_pin_rocm.group(1)), int(_pin_rocm.group(2)))
        if _pin_rocm and _pin_rocm.group(2) is not None
        else None
    )
    # Three-part +rocmA.B.C marks AMD's per-arch wheel; pytorch.org uses two.
    _inst_rocm = re.search(r"\+rocm(\d+)\.(\d+)", installed_ver)
    _inst_ver = (int(_inst_rocm.group(1)), int(_inst_rocm.group(2))) if _inst_rocm else None
    _inst_is_perarch = re.search(r"\+rocm\d+\.\d+\.\d+", installed_ver) is not None
    _inst_has_rocm = re.search(r"\+rocm", installed_ver) is not None
    _inst_rel = re.match(r"^(\d+)\.(\d+)", installed_ver)
    _inst_is_211 = (
        (int(_inst_rel.group(1)), int(_inst_rel.group(2))) >= (2, 11) if _inst_rel else False
    )

    if leaf.startswith("gfx"):
        _family = _installed_rocm_wheel_family()
        if _family is not None and _family != leaf:
            return True
        # On torch 2.11 floor leaves, 2.10 builds keep the _grouped_mm bug.
        if leaf in _ROCM_GFX_TORCH211_LEAVES:
            return not (_inst_is_211 and _inst_is_perarch)
        # Without a floor, family decides, else pinned gfx90a reinstalls every update.
        if _family is not None and _inst_is_perarch:
            return False
        return (not _inst_has_rocm) or _inst_is_211

    if _pin_major is not None and _pin_ver is None:
        if _inst_ver is not None:
            return _inst_ver[0] != _pin_major
        return not _inst_has_rocm

    _pin_is_211 = _pin_ver in _ROCM_KNOWN_TORCH211_VERSIONS if _pin_ver is not None else False
    if _pin_ver is not None and _inst_ver is not None:
        if _pin_ver != _inst_ver:
            return True
        if _pin_is_211 and _inst_rel is not None:
            _ceiling = _ROCM72_WSL_TORCH_CEILING if _is_wsl() else _ROCM72_TORCH_CEILING
            if not ((2, 11) <= (int(_inst_rel.group(1)), int(_inst_rel.group(2))) < _ceiling):
                return True
        return False
    if not _inst_has_rocm:
        return True
    return _pin_is_211 != _inst_is_211


# Own XPU range: the xpu index serves past our ceiling, and unsloth raises below 2.6 on XPU.
# Kept in step with install.sh by tests/sh/test_xpu_torch_spec_parity.sh.
_XPU_TORCH_PKG_SPEC: tuple[str, str, str] = (
    "torch>=2.6,<2.11.0",
    "torchvision>=0.21,<0.26.0",
    "torchaudio>=2.6,<2.11.0",
)


def _explicit_xpu_torch_index_url() -> "str | None":
    url = _explicit_torch_index_url()
    if url is None:
        return None
    return url if _torch_index_leaf(url) == "xpu" else None


def _explicit_cpu_torch_index_url() -> "str | None":
    url = _explicit_torch_index_url()
    if url is None:
        return None
    return url if _torch_index_leaf(url) == "cpu" else None


def _is_cuda_family_leaf(leaf: str) -> bool:
    return re.fullmatch(r"cu[0-9]+", leaf) is not None


def _explicit_cuda_torch_index_url() -> "str | None":
    url = _explicit_torch_index_url()
    if url is None:
        return None
    return url if _is_cuda_family_leaf(_torch_index_leaf(url)) else None


def _explicit_unknown_family_torch_index_url() -> "str | None":
    leaf = _explicit_torch_index_family()
    if leaf is None:
        return None
    if _is_pip_rocm_family_leaf(leaf) or leaf == "cpu" or _is_cuda_family_leaf(leaf):
        return None
    # "" = inexpressible pin: it installed nothing, so no provenance.
    return _explicit_torch_index_url() or ""


def _deliberate_cpu_torch() -> bool:
    return _explicit_cpu_torch_index_pin() or _expected_torch_flavor_was_pinned("cpu")


def _ensure_cuda_torch(*, probe_only: bool = False) -> "bool | None":
    """probe_only installs nothing; True: would repair; False: mirror lacks index, abort."""
    if _TORCH_BACKEND not in ("", "cuda"):
        return
    if _explicit_unknown_family_torch_index_url() is not None:
        return
    _pin_family = _explicit_torch_index_family() or ""
    _pin_unusable = _explicit_torch_index_is_unusable()
    if _pin_unusable and not _is_cuda_family_leaf(_pin_family):
        return
    # install.ps1 owns Windows torch.
    if IS_MACOS or IS_WINDOWS or NO_TORCH:
        return
    if os.environ.get("UNSLOTH_ROCM_TORCH_INSTALLED") == "1":
        return
    # Must match _ensure_rocm_torch's route check, or they fight.
    if (
        _rocm_torch_explicitly_requested()
        and not _is_cuda_family_leaf(_pin_family)
        and _forced_rocm_route_is_viable()
    ):
        if not probe_only and _rocm_torch_request_is_recorded_only():
            _safe_print(_KEEPING_RECORDED_ROCM_TORCH)
        return
    _cuda_pinned = _explicit_cuda_torch_index_url() is not None or _pin_unusable
    _cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not _cuda_pinned and _cvd is not None and _cvd.strip() in ("", "-1"):
        return
    if not _cuda_pinned and not _has_usable_nvidia_gpu():
        return

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not _ran:
        return
    if not _importable:
        if not _cuda_pinned:
            return
        if probe_only:
            return True
        index_url = _detect_cuda_torch_index_url()
        if index_url is None:
            return False
        _torch_pkg, _vision_pkg, _audio_pkg = _cuda_repair_torch_specs(
            index_url, _CUDA_TORCH_PKG_SPEC
        )
        _safe_print(
            f"   torch cannot import but an explicit CUDA index is pinned -- reinstalling "
            f"CUDA torch from {_strip_index_url_credentials(index_url)}"
        )
        pip_install(
            "CUDA torch repair",
            "--force-reinstall",
            "--no-cache-dir",
            _torch_pkg,
            _vision_pkg,
            _audio_pkg,
            "--index-url",
            index_url,
            constrain = False,
        )
        return
    if _version is None:
        return
    # Untagged wheels (PyPI forbids +cuXXX) have only torch.version.cuda.
    _ver = _version.lower()
    _cu_match = re.search(r"\+(cu\d+)", _ver)
    _marker = "hip" if (_hip or "rocm" in _ver) else ("cuda" if _cuda else "cpu")
    _installed_cu = _cu_match.group(1) if _cu_match else ""
    _installed_release = _ver.split("+", 1)[0]
    _runtime_cu = ("cu" + _cuda.replace(".", "")) if _cuda else ""
    _pin_leaf = _pin_family
    _pinned_cuda = _is_cuda_family_leaf(_pin_leaf)
    if _marker == "hip":
        _why = "torch is a ROCm build on an NVIDIA host"
    elif _marker == "cpu" and _pinned_cuda:
        _why = "torch is a CPU build but an explicit CUDA index is pinned"
    elif _marker == "cuda" and _pinned_cuda and _installed_cu != _pin_leaf:
        _installed_desc = _installed_cu if _installed_cu else "an untagged CUDA build"
        _why = f"torch is {_installed_desc} but the pinned CUDA index is {_pin_leaf}"
    elif _marker == "cuda" and not _pinned_cuda:
        # The sm spans are the x86_64 build matrix.
        if platform.machine().lower() not in ("x86_64", "amd64"):
            return
        _family = _installed_cu or _runtime_cu
        _span = _cuda_family_sm_range(_family, _installed_release)
        if _span is None:
            return
        _sms = _host_compute_sms()
        if not _sms or _span_covers(_span, _sms):
            return
        # Never trade one partial family for another, or reinstall the same one forever.
        _target = _torch_index_leaf(_detect_cuda_torch_index_family() or "")
        _target_span = _cuda_family_sm_range(_target)
        if _target_span is None or not _span_covers(_target_span, _sms):
            return
        _why = (
            f"torch is {_family} but this host has GPUs outside its sm_{_span[0]}-{_span[1]} range"
        )
    elif (
        _marker == "cpu"
        and not _deliberate_cpu_torch()
        and _is_cuda_family_leaf(
            _torch_index_leaf(_detect_cuda_torch_index_family(known_only = True) or "")
        )
    ):
        # An unreadable driver's cu126 default doesn't prove it runs CUDA.
        _recorded = _RECORDED_TORCH_TAG or ""
        _why = "torch is a CPU build on an NVIDIA host" + (
            f" although this install recorded {_recorded}"
            if _is_cuda_family_leaf(_recorded)
            else ""
        )
    else:
        return

    if probe_only:
        return True
    index_url = _detect_cuda_torch_index_url()
    if index_url is None:
        return False
    _torch_pkg, _vision_pkg, _audio_pkg = _cuda_repair_torch_specs(index_url, _CUDA_TORCH_PKG_SPEC)
    _safe_print(
        f"   {_why} -- reinstalling CUDA torch from {_strip_index_url_credentials(index_url)}\n"
        f"   (set UNSLOTH_FORCE_ROCM_TORCH=1 to keep ROCm torch, or "
        f"UNSLOTH_TORCH_BACKEND=cpu for a deliberate CPU torch)"
    )
    pip_install(
        "CUDA torch repair",
        "--force-reinstall",
        "--no-cache-dir",
        _torch_pkg,
        _vision_pkg,
        _audio_pkg,
        "--index-url",
        index_url,
        constrain = False,
    )


# Must match hardware.py and install.sh's _intel_xpu_gpu_id.
_INTEL_XPU_PCI_ID_RANGES = ((0x5690, 0x56C2), (0xE200, 0xE2FF))
_INTEL_XPU_PCI_IDS = frozenset((
    0x7D55, 0x7D51, 0x64A0, 0xB080, 0xB081, 0xB082, 0xB083,  # Core Ultra Arc iGPUs
    0xB084, 0xB085, 0xB086, 0xB087,  # PTL Arc Pro (Mesa iris_pci_ids.h)
    0x0BD0, 0x0BD4, 0x0BD5, 0x0BD6, 0x0BD7, 0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB, 0x0B69, 0x0B6E,  # PVC
))  # fmt: skip
_PCI_DEVICES_ROOT = "/sys/bus/pci/devices"
_INTEL_DEVICE_FILTER_VARS = (
    "ONEAPI_DEVICE_SELECTOR",
    "SYCL_DEVICE_FILTER",
    "SYCL_DEVICE_ALLOWLIST",
)


def _intel_xpu_auto_route_holds() -> bool:
    if os.environ.get("UNSLOTH_DISABLE_XPU_AUTO", "0") == "1":
        return False
    # Level Zero reads an empty or "default" ZE_AFFINITY_MASK as unset.
    ze_mask_set = os.environ.get("ZE_AFFINITY_MASK", "default") not in ("", "default")
    if (
        ze_mask_set
        or any(v in os.environ for v in _INTEL_DEVICE_FILTER_VARS)
        or os.environ.get("UNSLOTH_ROCM_GFX_ARCH")
    ):
        return False
    return _intel_xpu_listed_alone()


def _intel_xpu_listed_alone() -> bool:
    intel = False
    try:
        devices = sorted(Path(_PCI_DEVICES_ROOT).iterdir())
    except OSError:
        return False
    for dev in devices:
        try:
            vendor = (dev / "vendor").read_text(encoding = "utf-8").strip().lower()
            if not (dev / "class").read_text(encoding = "utf-8").strip().lower().startswith("0x03"):
                continue
            if vendor == "0x1002":
                return False
            if vendor != "0x8086":
                continue
            device_id = int((dev / "device").read_text(encoding = "utf-8").strip(), 16)
        except (OSError, ValueError):
            continue
        if device_id in _INTEL_XPU_PCI_IDS or any(
            lo <= device_id <= hi for lo, hi in _INTEL_XPU_PCI_ID_RANGES
        ):
            intel = True
    return intel


def _record_torch_choice(tag: str, pinned: bool) -> None:
    global _RECORDED_TORCH_TAG, _RECORDED_TORCH_TAG_PINNED
    _RECORDED_TORCH_TAG, _RECORDED_TORCH_TAG_PINNED = tag, pinned


def _unchosen_cpu_torch_on_intel_xpu(probe_only: bool) -> bool:
    if (
        _explicit_torch_index_family() is not None
        or _TORCH_BACKEND
        or _RECORDED_TORCH_TAG not in (None, "cpu")
        or _deliberate_cpu_torch()
        or platform.machine().lower() not in ("x86_64", "amd64")
        or _is_wsl()
    ):
        return False
    opted_out = os.environ.get("UNSLOTH_DISABLE_XPU_AUTO", "0") == "1"
    if not (_intel_xpu_listed_alone() if opted_out else _intel_xpu_auto_route_holds()):
        return False
    if _has_usable_nvidia_gpu() or _has_rocm_gpu():
        return False
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not (_ran and _importable and _version):
        return False
    label = _version.lower()
    if _is_gpu_torch_label(label) or _hip or _cuda or _TORCH_RUNTIME_XPU:
        if "+xpu" in label and not opted_out and not probe_only:
            _record_torch_choice("xpu", False)
        return False
    if opted_out:
        if not probe_only:
            _record_torch_choice("cpu", True)
        return False
    if _xpu_move_was_tried():
        return False
    # Only a released build can be put back if the move fails.
    return re.fullmatch(r"\d+\.\d+\.\d+\+cpu", label) is not None


_XPU_TORCH_DISK_BYTES = 8 * 1024**3
_XPU_MOVE_TRIED_KEY = "xpu_move_tried"
_XPU_MOVE_DECLINED = False


def _xpu_move_version() -> str:
    return _installed_distribution_version(os.environ.get("STUDIO_PACKAGE_NAME", "unsloth")) or ""


def _xpu_move_was_tried() -> bool:
    return _XPU_MOVE_DECLINED or bool(_XPU_MOVE_TRIED) and _XPU_MOVE_TRIED == _xpu_move_version()


def _keep_cpu_torch(why: str, *, tried: bool = False) -> None:
    global _XPU_MOVE_DECLINED, _XPU_MOVE_TRIED
    _XPU_MOVE_DECLINED = True
    if tried:
        _XPU_MOVE_TRIED = _xpu_move_version()
        why += "; the next Unsloth version tries again, and Repair installation does it now"
    _safe_print(f"   this Intel GPU keeps the CPU build of PyTorch: {why}")


def _disk_short_for_xpu_torch() -> str:
    folders = [sys.prefix]
    if not USE_UV or _uv_env_flag("UV_NO_CACHE"):
        folders.append(tempfile.gettempdir())
    else:
        cache = os.environ.get("UV_CACHE_DIR") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "uv"
        )
        folders.append(cache)
    for folder in folders:
        path = Path(folder).absolute()
        while not path.exists() and path != path.parent:
            path = path.parent
        try:
            if shutil.disk_usage(path).free < _XPU_TORCH_DISK_BYTES:
                return str(path)
        except OSError:
            continue
    return ""


def _torch_trio_versions() -> dict[str, str]:
    importlib.invalidate_caches()
    found = {n: _installed_distribution_version(n) for n in ("torch", "torchvision", "torchaudio")}
    return {name: version for name, version in found.items() if version}


def _move_cpu_torch_to_xpu() -> None:
    pin = _pytorch_whl_leaf_url("xpu")
    if pin is None:
        return _keep_cpu_torch("this mirror has no XPU index")
    if _uv_is_offline():
        return _keep_cpu_torch("UV_OFFLINE is set, so the XPU build waits for an online update")
    short = _disk_short_for_xpu_torch()
    if short:
        return _keep_cpu_torch(
            f"the XPU build needs 8 GB of free disk space at {short}", tried = True
        )
    _safe_print(
        f"   this Intel GPU can train and run models with XPU PyTorch, but the CPU build is "
        f"installed -- replacing it from {_strip_index_url_credentials(pin)} (2.4 GB download, "
        f"about 7 GB on disk; set UNSLOTH_DISABLE_XPU_AUTO=1 to keep the CPU build)"
    )
    before = _torch_trio_versions()
    with _install_heartbeat("XPU PyTorch"):
        installed = pip_install_try(
            "XPU torch repair",
            "--force-reinstall",
            "--no-cache-dir",
            *_XPU_TORCH_PKG_SPEC,
            "--index-url",
            pin,
            constrain = False,
        )
    _invalidate_torch_runtime_probe()
    ran, importable, version, _hip, _cuda = _probe_torch_runtime(ask_xpu_card = True)
    works = bool(ran and importable and version)
    if installed and works and "+xpu" in version.lower():
        _record_torch_choice("xpu", False)
        if _TORCH_RUNTIME_XPU_CARD == "False":
            _safe_print(
                "   XPU PyTorch is installed but finds no Intel GPU, so training stays off: Intel's "
                "compute driver (Level Zero) is missing or too old. Install intel-compute-runtime "
                "and oneapi-level-zero on Fedora, or libze-intel-gpu1 and libze1 on Ubuntu 24.04 "
                "and newer, then restart Unsloth"
            )
        return
    if not works or _torch_trio_versions() != before:
        _restore_cpu_torch(before)
    _keep_cpu_torch(
        "the XPU build does not load here"
        if installed
        else "the XPU build could not be installed (UNSLOTH_VERBOSE=1 shows why)",
        tried = True,
    )


def _restore_cpu_torch(versions: dict[str, str]) -> None:
    left = _torch_trio_versions()
    for name in versions:
        # A copy cut off by a full disk has no metadata, so uv would leave its files and need their space.
        if name not in left:
            shutil.rmtree(Path(sysconfig.get_path("platlib")) / name, ignore_errors = True)
    pip_install(
        "CPU torch restore",
        "--force-reinstall",
        "--no-cache-dir",
        *(f"{name}=={version.partition('+')[0]}" for name, version in versions.items()),
        "--index-url",
        _pytorch_whl_leaf_url("cpu") or "",
        constrain = False,
    )


def _ensure_xpu_torch(probe_only: bool = False) -> "bool | None":
    """Windows is setup.ps1's. False: mirror lacks XPU index, abort. probe_only installs nothing."""
    if NO_TORCH or IS_MACOS or IS_WINDOWS:
        return
    if _unchosen_cpu_torch_on_intel_xpu(probe_only):
        if probe_only:
            return _pytorch_whl_leaf_url("xpu") is not None
        _move_cpu_torch_to_xpu()
        return
    pin = _explicit_xpu_torch_index_url()
    _source = "an explicit XPU index is pinned"
    if pin is None and _explicit_torch_index_family() != "xpu":
        if (
            _explicit_torch_index_family() is not None
            or (_TORCH_BACKEND or _RECORDED_TORCH_TAG) != "xpu"
        ):
            return
        # A stated backend skips the Intel auto-route check; resolved or recorded ones don't.
        stated = (
            _TORCH_BACKEND == "xpu"
            and os.environ.get("UNSLOTH_TORCH_BACKEND_SOURCE", "").strip().lower() != "resolved"
        )
        if not _TORCH_BACKEND and (_has_usable_nvidia_gpu() or _has_rocm_gpu()):
            return
        if not stated and not _intel_xpu_auto_route_holds():
            return
        pin = _pytorch_whl_leaf_url("xpu")
        _source = "this install selected XPU torch for its Intel GPU"

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not _ran:
        # A hang with a supported wheel on disk is a stalled driver; don't reinstall.
        if _xpu_wheel_supported_on_disk():
            if probe_only:
                return
            _safe_print(
                _red(
                    "   torch did not respond in time; the installed XPU build is supported, "
                    "so this is the Intel GPU compute driver -- update it and re-run"
                )
            )
            return
        _why = "torch could not be probed"
    elif _importable:
        if _version is None:
            return  # Base install step handles missing torch.
        # Version range must match _XPU_TORCH_PKG_SPEC.
        _ver = _version.lower()
        _rel = _ver.split("+")[0].split(".")
        _n = tuple(int(x) for x in _rel[:2] if x.isdigit())
        if "+xpu" in _ver and len(_n) == 2 and (2, 6) <= _n < (2, 11):
            return
        _why = "torch is not a supported XPU build"
    else:
        _why = "torch cannot import"

    if probe_only:
        return True
    if pin is None:
        return False
    _safe_print(
        f"   {_why} but {_source} -- reinstalling XPU torch from "
        f"{_strip_index_url_credentials(pin)}"
    )
    pip_install(
        "XPU torch repair",
        "--force-reinstall",
        "--no-cache-dir",
        *_XPU_TORCH_PKG_SPEC,
        "--index-url",
        pin,
        constrain = False,
    )


def _installed_torch_version_label() -> str:
    """Read off disk: metadata drops +xpu; import torch can hang on Intel."""
    try:
        # This run may have installed torch after finders cached site-packages.
        importlib.invalidate_caches()
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return ""
    if spec is None or not spec.origin:
        return ""
    try:
        text = (
            Path(spec.origin).with_name("version.py").read_text(encoding = "utf-8", errors = "replace")
        )
    except OSError:
        return ""
    match = re.search(r"""^__version__\s*=\s*['"]([^'"]*)['"]""", text, re.MULTILINE)
    return match.group(1) if match else ""


def _xpu_wheel_supported_on_disk() -> bool:
    """2.6 floor from unsloth/models/_utils.py; ceiling matches _XPU_TORCH_PKG_SPEC."""
    label = _installed_torch_version_label().lower()
    if "+xpu" not in label:
        return False
    nums = tuple(int(p) for p in label.split("+")[0].split(".")[:2] if p.isdigit())
    return len(nums) == 2 and (2, 6) <= nums < (2, 11)


def _ensure_venv_pip() -> bool:
    def _has_pip() -> bool:
        try:
            return (
                subprocess.run(
                    [sys.executable, "-m", "pip", "--version"],
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.DEVNULL,
                    timeout = 90,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

    if _has_pip():
        return True
    try:
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = 300,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    if _has_pip():
        return True
    pip_install_try("pip (bootstrap)", "pip", constrain = False)
    return _has_pip()


def _ensure_xpu_triton() -> None:
    """PyPI's triton and the one torch's XPU / ROCm wheels bring share package `triton`, so the wrong one can win."""
    if NO_TORCH or IS_MACOS:
        return
    if IS_WINDOWS and _handover_torch_flavor_tag():
        return
    family, gpu = "xpu", "Intel XPU"
    pin = _explicit_xpu_torch_index_url()
    if pin is None:
        label = _installed_torch_version_label().lower()
        rocm = re.search(r"\+(rocm\d+\.\d+)$", label)
        # A lapsed xpu pin's leftover +xpu wheel then counts as the pin.
        if "+xpu" in label:
            pin = _pytorch_whl_leaf_url("xpu")
        elif rocm:
            family, gpu = "rocm", "AMD ROCm"
            pin = _explicit_rocm_torch_index_url() or _pytorch_whl_leaf_url(rocm[1])
        if pin is None:
            return
    harm = f"it shadows torch {family.upper()} triton, so torch.compile may not work on this GPU"

    try:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.metadata as m\n"
                    "try:\n"
                    "    reqs = m.requires('torch') or []\n"
                    "except Exception:\n"
                    "    reqs = []\n"
                    "print('SPEC=' + next((r.split(';')[0].strip() "
                    "for r in reqs if 'triton' in r.lower()), ''))\n"
                    "print('GENERIC=' + next((d.version for d in m.distributions() "
                    "if (d.metadata['Name'] or '').lower().replace('_','-') == 'triton'), ''))\n"
                ),
            ],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            timeout = 90,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if probe.returncode != 0:
        return
    out = probe.stdout.decode(errors = "replace")
    spec = next((ln[5:].strip() for ln in out.splitlines() if ln.startswith("SPEC=")), "")
    generic = next((ln[8:].strip() for ln in out.splitlines() if ln.startswith("GENERIC=")), "")
    # AMD's own index names its build plain `triton`: nothing to replace there.
    if not generic or family not in re.split(r"[=<>!~]", spec.lower())[0]:
        return

    _safe_print(f"   replacing triton {generic} with {spec} ({gpu})")
    if not _ensure_venv_pip():
        _safe_print(
            _red(
                f"   no pip in the venv to fetch {spec}; generic triton {generic} left in "
                f"place -- {harm}"
            )
        )
        return

    # Order: pip download (uv lacks it), uninstall, install; a later uninstall deletes the new files.
    tmp = tempfile.mkdtemp(prefix = "unsloth_triton_")
    try:
        _dl_cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "-d",
            tmp,
            spec,
            "--index-url",
            pin,
        ]
        try:
            dl = subprocess.run(
                _dl_cmd,
                env = _install_env_for_cmd(_dl_cmd),
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                timeout = 900,
            )
        except (OSError, subprocess.TimeoutExpired):
            dl = None
        wheels = glob.glob(os.path.join(tmp, "*.whl"))
        if dl is None or dl.returncode != 0 or not wheels:
            _safe_print(
                _red(
                    f"   could not fetch {spec}; generic triton {generic} left in place -- "
                    f"{harm}"
                )
            )
            return
        _count_install_action()
        removed = subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "triton"],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
        )
        if removed.returncode != 0:
            _safe_print(
                _red(
                    f"   could not remove generic triton {generic}; leaving it in place -- "
                    f"{harm}"
                )
            )
            return
        # pip_install exits on failure: no completion manifest without triton.
        pip_install(
            f"triton ({gpu})",
            "--force-reinstall",
            "--no-deps",
            wheels[0],
            constrain = False,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors = True)


def _installed_torch_label_on_disk() -> str:
    try:
        spec = importlib.util.find_spec("torch")
        if spec is None or not spec.origin:
            return ""
        text = (Path(spec.origin).parent / "version.py").read_text(
            encoding = "utf-8", errors = "replace"
        )
    except Exception:
        return ""
    m = re.search(r"^__version__ = '([^']*)'", text, re.M)
    return m.group(1).lower() if m else ""


def _is_gpu_torch_label(label: str) -> bool:
    return "+xpu" in label or "+rocm" in label or bool(re.search(r"\+cu\d+", label))


def _ensure_cpu_torch() -> "bool | None":
    if NO_TORCH:
        return
    pin = _explicit_cpu_torch_index_url()
    _reason = "an explicit CPU index is pinned"
    if pin is None:
        if _rocm_miscomputing_host():
            _reason = "this AMD arch computes incorrectly under ROCm (studio/ROCM_RDNA2_APU.md)"
        elif _explicit_torch_index_family() != "cpu":
            return
        pin = _pytorch_whl_leaf_url("cpu")

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not _ran:
        # Hung imports may be wedged drivers; continue only for a GPU label on disk.
        if not _is_gpu_torch_label(_installed_torch_label_on_disk()):
            return
    if not _ran or not _importable:
        # Base update won't reinstall an installed but unimportable torch.
        if pin is None:
            return False
        _torch_pkg, _vision_pkg, _audio_pkg = _CPU_TORCH_PKG_SPEC
        _safe_print(
            f"   torch cannot import and {_reason} -- reinstalling "
            f"CPU torch from {_strip_index_url_credentials(pin)}"
        )
        pip_install(
            "CPU torch repair",
            "--force-reinstall",
            "--no-cache-dir",
            _torch_pkg,
            _vision_pkg,
            _audio_pkg,
            "--index-url",
            pin,
            constrain = False,
        )
        return
    if _version is None:
        return  # Base install step handles missing torch.
    # XPU sets neither .cuda nor .hip.
    _ver = _version.lower()
    _is_gpu_build = (
        bool(_hip)
        or "rocm" in _ver
        or bool(_cuda)
        or bool(re.search(r"\+cu\d+", _ver))
        or "+xpu" in _ver
        or bool(_TORCH_RUNTIME_XPU)
    )
    if not _is_gpu_build:
        return

    if pin is None:
        return False
    _safe_print(
        f"   torch is a GPU build but {_reason} -- reinstalling "
        f"CPU torch from {_strip_index_url_credentials(pin)}"
    )
    _torch_pkg, _vision_pkg, _audio_pkg = _CPU_TORCH_PKG_SPEC
    pip_install(
        "CPU torch repair",
        "--force-reinstall",
        "--no-cache-dir",
        _torch_pkg,
        _vision_pkg,
        _audio_pkg,
        "--index-url",
        pin,
        constrain = False,
    )


def _torch_flavor_tag(version: str) -> str:
    """Must match install.ps1 and setup.ps1 flavor tags."""
    value = str(version).strip().lower()
    if not value:
        return ""
    match = re.search(r"\+(cu\d+)", value)
    if match:
        return match.group(1)
    if "+rocm" in value:
        return "rocm"
    if "+xpu" in value:
        return "xpu"
    return "cpu"


def _gpu_family_from_runtime_markers(hip: str, cuda: str) -> str:
    if hip:
        return "rocm"
    if cuda:
        return "cuda"
    return "xpu"


def _resident_torch_flavor_tag() -> str:
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if _ran:
        if not _importable or not _version:
            return ""
        tag = _torch_flavor_tag(_version)
        # Untagged is CPU on Windows but may be a private/source GPU build elsewhere.
        if tag == "cpu" and (_hip or _cuda or _TORCH_RUNTIME_XPU):
            return _gpu_family_from_runtime_markers(_hip, _cuda)
        return tag
    label = _installed_torch_label_on_disk()
    return _torch_flavor_tag(label) if label else ""


def _torch_build_is_gpu() -> bool:
    """FAIL verdict only: unanswered probe plus no disk label counts as GPU."""
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if _ran and _importable and _version:
        return (
            _is_gpu_torch_label(_version.lower())
            or bool(_hip)
            or bool(_cuda)
            or bool(_TORCH_RUNTIME_XPU)
        )
    label = _installed_torch_label_on_disk()
    return (not label) or _is_gpu_torch_label(label)


def _handover_torch_flavor_tag() -> str:
    return os.environ.get("UNSLOTH_EXPECTED_TORCH_TAG", "").strip().lower()


def _expected_torch_flavor_tag() -> str:
    """The setup script's UNSLOTH_EXPECTED_TORCH_TAG outranks an index pin, which outranks the recorded flavor; "" if nothing can say."""
    env = _handover_torch_flavor_tag()
    if env:
        # Unpinned "cpu" handover may be an empty GPU probe, so a CUDA manifest can beat it.
        if env == "cpu" and not _explicit_cpu_torch_index_pin():
            recorded = (_RECORDED_TORCH_TAG or "").strip().lower()
            if _is_cuda_family_leaf(recorded) and _has_usable_nvidia_gpu():
                # The driver's family keeps cpu on old drivers; a CUDA pin outranks it.
                pinned = _explicit_torch_index_family() or ""
                driver = pinned if _is_cuda_family_leaf(pinned) else _driver_cuda_torch_flavor_tag()
                if not driver:
                    return env
                _safe_print(
                    f"   [WARN] the installer handed over a CPU torch expectation, but this venv "
                    f"was recorded as {recorded} and an NVIDIA GPU is still present; "
                    f"enforcing {driver}."
                )
                return driver
        return env
    leaf = _explicit_torch_index_family()
    if leaf is not None:
        if _is_pip_rocm_family_leaf(leaf):
            return "rocm"
        if _is_cuda_family_leaf(leaf) or leaf in ("xpu", "cpu"):
            return leaf
    if _TORCH_BACKEND in ("cpu", "cuda", "rocm", "xpu"):
        _installed = _torch_flavor_tag(_installed_torch_version_label())
        # "cuda" names a family: take the wheel's cu tag, else a removed CPU pin lives on.
        if _TORCH_BACKEND == "cuda":
            if _is_cuda_family_leaf(_installed):
                return _installed
        elif _installed == _TORCH_BACKEND:
            return _TORCH_BACKEND
    unknown_pin = _explicit_unknown_family_torch_index_url()
    if unknown_pin is not None:
        return "" if unknown_pin else (_RECORDED_TORCH_TAG or "")
    if IS_WINDOWS and _windows_forced_rocm_is_viable():
        return "rocm"
    if _RECORDED_TORCH_TAG:
        return _RECORDED_TORCH_TAG
    if _explicit_torch_index_family() is None and not _has_usable_nvidia_gpu():
        return ""
    return _torch_index_leaf(_detect_cuda_torch_index_family() or "")


def _expected_torch_flavor_is_explicit() -> bool:
    if _handover_torch_flavor_tag():
        return True
    if _explicit_torch_index_family() is not None:
        return True
    return bool(_RECORDED_TORCH_TAG)


def _recordable_torch_flavor_tag(resolved: str) -> str:
    # Dependency steps may have moved torch under an unusable pin: record what is resident.
    if _explicit_torch_index_is_unusable():
        return _resident_torch_flavor_tag()
    if resolved:
        return resolved
    if _explicit_unknown_family_torch_index_url():
        return ""
    return _RECORDED_TORCH_TAG or ""


def _index_leaf_flavor_family(leaf: str) -> str:
    leaf = (leaf or "").strip().lower()
    if leaf in ("cpu", "xpu"):
        return leaf
    if _is_pip_rocm_family_leaf(leaf):
        return "rocm"
    if _is_cuda_family_leaf(leaf):
        return "cuda"
    return ""


def _flavor_tag_family(tag: str) -> str:
    tag = (tag or "").strip().lower()
    return "cuda" if tag.startswith("cu") else tag


def _expected_torch_flavor_was_pinned(flavor: str = "") -> bool:
    """Ignores setup.ps1's handover, also set for an automatic CPU choice."""

    def _names_it(family: str) -> bool:
        return True if not flavor else family == _flavor_tag_family(flavor)

    if _explicit_torch_index_is_unusable():
        resident = _resident_torch_flavor_tag()
        pin_family = _explicit_torch_index_family() or ""
        if resident and (
            pin_family == resident or (_is_pip_rocm_family_leaf(pin_family) and resident == "rocm")
        ):
            return True
        # A dependency move to another leaf must not inherit the old leaf's pin bit.
        return (
            bool(_RECORDED_TORCH_TAG_PINNED)
            and bool(resident)
            and resident == _RECORDED_TORCH_TAG
            and flavor == resident
        )

    # URL wins, as in install.sh; a stale family must not pin a GPU-less host.
    pin_family = _explicit_torch_index_family()
    if pin_family is not None and _names_it(_index_leaf_flavor_family(pin_family)):
        return True
    # install.sh marks index-derived backends "resolved"; unmarked is a preference.
    if (
        _TORCH_BACKEND in ("cpu", "cuda", "rocm", "xpu")
        and os.environ.get("UNSLOTH_TORCH_BACKEND_SOURCE", "").strip().lower() != "resolved"
        and _names_it(_TORCH_BACKEND)
    ):
        return True
    if flavor and any(
        family and family != _flavor_tag_family(flavor)
        for family in _flavor_families_this_run_named()
    ):
        return False
    return bool(_RECORDED_TORCH_TAG_PINNED) and _names_it(
        _flavor_tag_family(_RECORDED_TORCH_TAG or "")
    )


def _flavor_families_this_run_named() -> tuple[str, ...]:
    named: list[str] = []
    pin_family = _explicit_torch_index_family()
    if pin_family is not None:
        named.append(_index_leaf_flavor_family(pin_family))
    if (
        _TORCH_BACKEND in ("cpu", "cuda", "rocm", "xpu")
        and os.environ.get("UNSLOTH_TORCH_BACKEND_SOURCE", "").strip().lower() != "resolved"
    ):
        named.append(_TORCH_BACKEND)
    return tuple(named)


def _expected_torch_index_url(tag: str) -> "str | None":
    """Exact URLs keep mirror credentials; use only if leaf is the tag (setup.ps1 can send /cpu for rocm)."""
    url = os.environ.get("UNSLOTH_TORCH_INSTALL_INDEX_URL", "").strip()
    if url:
        url = _trim_index_path_slashes(url)
        if _torch_index_leaf(url) == tag:
            return url
    pin = _explicit_torch_index_url()
    if pin is not None and _torch_index_leaf(pin) == tag:
        return pin
    return _pytorch_whl_leaf_url(tag)


def _explicit_cpu_torch_index_pin() -> bool:
    """Pins only: setup.ps1's cpu tag from an empty nvidia-smi must not downgrade CUDA."""
    return _explicit_torch_index_family() == "cpu"


# Never equals an expected tag; truthy so `if not _now` can't swallow it.
_TORCH_TAG_UNIMPORTABLE = "unimportable"


def _installed_flavor_tag_now(expected: str = "") -> str:
    """ "" means unreadable, not "cpu"."""
    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if _ran and _importable and _version:
        tag = _torch_flavor_tag(_version)
        if expected == "cpu" and tag == "cpu" and (_hip or _cuda or _TORCH_RUNTIME_XPU):
            return _gpu_family_from_runtime_markers(_hip, _cuda)
        return tag
    if _ran:
        # version.py of a half-written, unimportable wheel can report the requested tag.
        return _TORCH_TAG_UNIMPORTABLE
    label = _installed_torch_label_on_disk()
    return _torch_flavor_tag(label) if label else ""


def _warn_repair_left_torch_unimportable(expected: str) -> bool:
    """Report a repair whose wheel cannot be imported, and fail. Always returns False.

    Distinct from _warn_wrong_flavor and _warn_still_cpu: the family on disk may well be
    the requested one, so naming it would send the reader after a wheel that is already
    correct. What is wrong is that it does not load.
    """
    _safe_print("")
    _safe_print(
        f"   [WARN] PyTorch was reinstalled for {expected} but the result cannot be imported."
    )
    _safe_print("   [WARN] The venv is not usable in this state.")
    _safe_print("   [WARN] Re-run this installer, or reinstall the build for your GPU manually.")
    _safe_print("   [WARN]     irm https://unsloth.ai/install.ps1 | iex")
    return False


def _warn_wrong_flavor(expected: str, installed: str) -> bool:
    _safe_print("")
    _safe_print(
        f"   [WARN] PyTorch is a {installed} build but {expected} was expected for this machine."
    )
    _safe_print("   [WARN] The repair did not install the requested build.")
    _safe_print("   [WARN] Re-run this installer, or reinstall the build for your GPU manually.")
    _safe_print("   [WARN]     irm https://unsloth.ai/install.ps1 | iex")
    return False


def _warn_still_cpu(expected: str) -> bool:
    """Fail, or a CPU-only torch is reported as "dependencies up to date"."""
    _safe_print("")
    _safe_print(
        f"   [WARN] PyTorch is CPU-only but a {expected} GPU build was expected for this machine."
    )
    _safe_print("   [WARN] Training and GPU inference will run on CPU until this is fixed.")
    _safe_print(
        "   [WARN] Re-run this installer, or reinstall the GPU build manually for your GPU."
    )
    _safe_print("   [WARN]     irm https://unsloth.ai/install.ps1 | iex")
    return False


def _uninstall_distribution(name: str) -> bool:
    cmd = uninstall_command(
        name, use_uv = USE_UV and bool(shutil.which("uv")), uv_needs_system = UV_NEEDS_SYSTEM
    )
    _count_install_action()
    removed = subprocess.run(cmd, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    return removed.returncode == 0


def _last_pass_end_ms() -> "float | None":
    if os.environ.get(_INSTALLER_RERUN_ENV) == "1":
        try:
            return float(os.environ[_LAST_PASS_ENV])
        except (KeyError, ValueError):
            return None
    manifest = install_manifest.read_manifest() or install_manifest.read_previous_manifest() or {}
    ended = manifest.get("completed_at_ms")
    return ended if isinstance(ended, (int, float)) else None


def _remove_dropped_packages(last_pass_ms: "float | None") -> None:
    if not _PASS_UNCONTENDED:
        return
    try:
        importlib.invalidate_caches()
        names, settled = install_manifest.dropped_packages(last_pass_ms, REQ_ROOT)
        removed = []
        for name in names:
            if not _uninstall_distribution(name):
                break
            removed.append(name)
        install_manifest.settle_dropped_packages([*settled, *removed])
    except Exception as exc:  # noqa: BLE001
        if VERBOSE:
            _note(f"kept the packages of older versions: {exc!r}")
        return
    if removed:
        _note(f"removed packages Studio no longer uses: {', '.join(removed)}")


def _resident_xformers_build_torch() -> "str | None":
    """Reads the same file as install.ps1; importing a mismatched xformers warns."""
    try:
        spec = importlib.util.find_spec("xformers")
    except Exception:
        return None
    locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    if not locations:
        return None
    try:
        with open(os.path.join(locations[0], "cpp_lib.json"), encoding = "utf-8") as fh:
            recorded = json.load(fh).get("version", {}).get("torch")
    except (OSError, ValueError, AttributeError):
        return None
    return recorded.strip() if isinstance(recorded, str) and recorded.strip() else None


def _install_torchao_for_torch(torch_version: "str | None", default_index: bool = False) -> None:
    """default_index uses PyPI: download.pytorch.org's rocm leaves don't serve Windows ROCm."""
    spec = _select_torchao_spec(torch_version)
    index = None if default_index else _torchao_index_url(torch_version)
    # --no-deps stops the post-repair caller replacing repaired torch.
    args = ["--no-deps", "--no-cache-dir"]
    needs_reinstall = _pin_needs_reinstall(spec, _torch_index_tag(torch_version) if index else "")
    if _may_skip_on_evidence() and not needs_reinstall:
        _note(f"torch {torch_version or 'unknown'} detected -- {spec} is already installed")
        _record_step("torchao", "skipped")
        return
    if needs_reinstall:
        args.insert(0, "--force-reinstall")
    _record_step("torchao", "ran")
    _note(
        f"torch {torch_version or 'unknown'} detected -- installing {spec}"
        + (f" from {_strip_index_url_credentials(index)}" if index else "")
    )
    if default_index:
        if not pip_install_try("Installing dependency overrides", *args, spec):
            _note(f"could not install {spec}; torchao export stays unavailable")
        return
    if not index:
        pip_install("Installing dependency overrides", *args, spec)
        return
    if pip_install_try("Installing dependency overrides", *args, "--index-url", index, spec):
        return
    _note(
        f"{_strip_index_url_credentials(index)} did not serve {spec} "
        "-- retrying from the default index; its kernels may be skipped"
    )
    pip_install("Installing dependency overrides", *args, spec)


def _resync_torch_coupled_packages(label_before: str) -> bool:
    """False: re-verify the venv. torchao needs --no-deps, or PyPI's CPU torch returns."""
    _label_after = str(_probe_installed_torch_version() or "")
    if not _label_after or _label_after == label_before:
        return True
    _touched_torch = False
    _release_moved = _label_after.split("+", 1)[0] != str(label_before).split("+", 1)[0]
    _family_moved = _label_after.partition("+")[2].strip().lower() != (
        str(label_before).partition("+")[2].strip().lower()
    )
    _cuda_moved = _cuda_major_from_torch_version(_label_after) != (
        _cuda_major_from_torch_version(str(label_before))
    )
    if _release_moved or _family_moved or _cuda_moved:
        try:
            _spec = _select_torchao_spec(_label_after)
            _ao_index = _torchao_index_url(_label_after)
            _ao_args = ["--force-reinstall", "--no-deps", "--no-cache-dir"]
            if _pin_needs_reinstall(_spec, _torch_index_tag(_label_after) if _ao_index else ""):
                _note(f"torch {_label_after} after repair -- reinstalling {_spec}")
                _touched_torch = True
                _ao_ok = pip_install_try(
                    "Re-matching torchao to the repaired torch",
                    *_ao_args,
                    *(("--index-url", _ao_index) if _ao_index else ()),
                    _spec,
                )
                if not _ao_ok and _ao_index:
                    _ao_ok = pip_install_try(
                        "Re-matching torchao to the repaired torch", *_ao_args, _spec
                    )
                if not _ao_ok:
                    # A CUDA 12 torchao can't load under cu130, so remove it.
                    if _cuda_moved and _uninstall_distribution("torchao"):
                        _note(
                            f"removed the torchao built for a different CUDA major; "
                            f"install {_spec} by hand to restore its kernels"
                        )
                    else:
                        _safe_print(
                            f"   [WARN] could not install {_spec} for the repaired torch; the "
                            f"torchao kernels will fall back to the slow path."
                        )
        except Exception as e:
            _safe_print(f"   [WARN] could not re-match torchao after the repair: {e}")
    try:
        _built_for = _resident_xformers_build_torch()
        if _built_for and _built_for != _label_after:
            _note(
                f"xFormers was built for torch {_built_for}, which is no longer "
                f"installed -- removing it so attention falls back to torch SDPA"
            )
            if not _uninstall_distribution("xformers"):
                _safe_print(
                    "   [WARN] could not remove the mismatched xFormers; its compiled "
                    "operations will stay unavailable until it is uninstalled by hand."
                )
    except Exception as e:
        _safe_print(f"   [WARN] could not re-check xFormers after the repair: {e}")
    return not _touched_torch


def _ensure_expected_torch_flavor(expected: "str | None" = None) -> bool:
    """`studio update` skips install.ps1; dependency step can pull CPU torch."""
    if NO_TORCH:
        return True
    if _is_win_arm64_interpreter() and _explicit_torch_index_url() is None:
        _installed = _probe_installed_torch_version()
        if _installed and _is_cuda_family_leaf(_torch_flavor_tag(_installed)):
            return True
    if _TORCH_BACKEND not in ("", "cuda", "rocm", "xpu", "cpu"):
        return True
    if expected is None:
        expected = _expected_torch_flavor_tag()
    # PIN only: setup.ps1 also publishes "cpu" on an empty nvidia-smi.
    _cpu_pinned = expected == "cpu" and (
        _explicit_cpu_torch_index_pin()
        or (
            _explicit_torch_index_is_unusable()
            and _RECORDED_TORCH_TAG == "cpu"
            and bool(_RECORDED_TORCH_TAG_PINNED)
        )
    )
    if not (_is_cuda_family_leaf(expected) or expected in ("xpu", "rocm") or _cpu_pinned):
        return True
    if _TORCH_BACKEND in ("rocm", "xpu", "cpu") and _TORCH_BACKEND != expected:
        return True
    _unknown_pin = _explicit_unknown_family_torch_index_url()
    if _unknown_pin and _torch_index_leaf(_unknown_pin) != expected:
        return True
    if _is_cuda_family_leaf(expected) and not _expected_torch_flavor_is_explicit():
        _cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if _cvd is not None and _cvd.strip() in ("", "-1"):
            return True

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if _ran and _importable and _version:
        installed_version = _version
    elif not _ran:
        # A wedged driver can hang `import torch`; read version.py.
        installed_version = _installed_torch_label_on_disk()
    else:
        return True
    if not installed_version:
        return True

    installed = _torch_flavor_tag(installed_version)
    # A private untagged CUDA build reads as "cpu" under a /cpu pin.
    if expected == "cpu" and installed == "cpu" and (_hip or _cuda or _TORCH_RUNTIME_XPU):
        installed = _gpu_family_from_runtime_markers(_hip, _cuda)
    if installed == expected or _keeps_newer_cuda13_torch(str(installed_version), expected):
        return True

    _safe_print(
        f"   PyTorch flavor mismatch (installed {installed}, need {expected}) -- "
        f"reinstalling correct build..."
    )
    if expected == "rocm":
        _ensure_rocm_torch()
        _now = _installed_flavor_tag_now(expected)
        if _now == _TORCH_TAG_UNIMPORTABLE:
            return _warn_repair_left_torch_unimportable(expected)
        if _now == expected:
            return True
        if not _now:
            return True if _torch_build_is_gpu() else _warn_still_cpu(expected)
        if not _torch_build_is_gpu():
            return _warn_still_cpu(expected)
        return _warn_wrong_flavor(expected, _now)

    index_url = _expected_torch_index_url(expected)
    if index_url is None:
        return _warn_wrong_flavor(expected, installed)
    _torch_pkg, _vision_pkg, _audio_pkg = (
        _XPU_TORCH_PKG_SPEC
        if expected == "xpu"
        else _cuda_repair_torch_specs(index_url, _TORCH_FLAVOR_REPAIR_PKG_SPEC)
    )
    # Keyed on INTERPRETER: emulated x64 venvs install win_amd64 wheels.
    _trio = [_torch_pkg, _vision_pkg, _audio_pkg]
    if _is_win_arm64_interpreter() and not _windows_arm64_has_torchaudio():
        _trio = [_torch_pkg, _vision_pkg]
    _label_before = str(installed_version)
    # --force-reinstall covers a pip fallback; constrain=False as constraints.txt resolves against PyPI's torch.
    pip_install(
        "PyTorch flavor repair",
        "--force-reinstall",
        "--no-cache-dir",
        *_trio,
        "--index-url",
        index_url,
        constrain = False,
    )

    # Check family: a mirror can answer /cu128 with a cached cu124 wheel.
    _now = _installed_flavor_tag_now(expected)
    if _now == _TORCH_TAG_UNIMPORTABLE:
        return _warn_repair_left_torch_unimportable(expected)
    if _now == expected:
        if _resync_torch_coupled_packages(_label_before):
            return True
        _after = _installed_flavor_tag_now(expected)
        if _after == _TORCH_TAG_UNIMPORTABLE:
            return _warn_repair_left_torch_unimportable(expected)
        if _after in (expected, ""):
            return True
        _safe_print("   [WARN] the post-repair package resync changed the torch build.")
        return _warn_wrong_flavor(expected, _after)
    if not _now:
        if expected == "cpu":
            return True
        return True if _torch_build_is_gpu() else _warn_still_cpu(expected)
    if expected != "cpu" and not _torch_build_is_gpu():
        return _warn_still_cpu(expected)
    return _warn_wrong_flavor(expected, _now)


def _missing_torch_needs_dependency_pass() -> bool:
    """Needs a live core requirement: unsloth-zoo's torch marker is false on Apple Silicon."""
    if NO_TORCH or _installed_distribution_version("torch") is not None:
        return False
    try:
        from importlib.metadata import PackageNotFoundError, requires
        from packaging.requirements import Requirement
    except ImportError:
        return False
    for package in _core_package_names(os.environ.get("STUDIO_PACKAGE_NAME", "unsloth")):
        try:
            lines = requires(package) or []
        except PackageNotFoundError:
            continue
        for line in lines:
            try:
                req = Requirement(line)
            except Exception:  # noqa: BLE001 - ignore malformed requirements
                continue
            if req.name.lower() == "torch" and (
                req.marker is None or req.marker.evaluate({"extra": ""})
            ):
                return True
    return False


def _cuda_torch_needs_dependency_pass() -> bool:
    try:
        return bool(_ensure_cuda_torch(probe_only = True))
    except Exception:  # noqa: BLE001 - a probe that cannot answer keeps the fast path
        return False


def _xpu_torch_needs_dependency_pass() -> bool:
    try:
        return bool(_ensure_xpu_torch(probe_only = True))
    except Exception:  # noqa: BLE001 - a probe that cannot answer keeps the fast path
        return False


def _amd_torch_needs_dependency_pass() -> bool:
    if NO_TORCH or not IS_LINUX:
        return False
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return False
    if _TORCH_BACKEND in ("cuda", "cpu", "xpu"):
        return False
    if _explicit_rocm_torch_index_url() is None:
        if _explicit_torch_index_family() is not None:
            return False
        # Outrank NVIDIA only with a route, or setup.sh reruns the pass forever.
        if _has_usable_nvidia_gpu() and not (
            _rocm_torch_explicitly_requested() and _forced_rocm_route_is_viable()
        ):
            return False
        if _visible_masks_select_no_gpu():
            return False
        _inferred_gfx = _infer_linux_amd_gfx_arch()
        _rocm_visible = _has_rocm_gpu()
        if not _rocm_visible and not _inferred_gfx:
            return False
        # Gate on readable runtime target, not host shape: mixed-arch hosts may be unambiguous.
        _selected_gfx, _selected_codes, _selected_spoof, _selected_host = _runtime_gfx_target(
            _inferred_gfx
        )
        if _selected_gfx is None:
            return False
        if _selected_spoof is not None:
            return True
        _pre_ran, _pre_imp, _pre_ver, _pre_hip, _pre_cuda = _probe_torch_runtime()
        _pre_torch = (_pre_ver or "").lower() if (_pre_ran and _pre_imp) else ""
        if (
            _pre_torch
            and not (_pre_hip or "rocm" in _pre_torch)
            and _linux_host_only_uncovered_amd(_selected_codes, _selected_host)
        ):
            return False
        if _pre_torch and _rocm_compat_reroute_pending(
            _selected_gfx, _detect_rocm_version() or (0, 0), _pre_torch
        ):
            return True
        _inferred_arm = (
            bool(_inferred_gfx)
            and bool((os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip() or not _rocm_visible)
            and _amd_arch_index_url(_inferred_gfx) is not None
        )
        # Per-arch repairs need no version: bundled-runtime hosts lack system ROCm.
        _family_repair_arm = _rocm_torch_family_needs_repair(
            _selected_gfx, _detect_rocm_version(), _selected_host
        )
        if not _inferred_arm and not _family_repair_arm:
            _ver = _detect_rocm_version()
            if _ver is None or _generic_pytorch_rocm_tag(_ver) is None:
                return False

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    if not (_ran and _importable) or not _version:
        return False
    if not (_hip or "rocm" in _version.lower()):
        return True
    if _wsl_rocm72_torch_unsafe(_version.lower()):
        return True
    # Ask only what _ensure_rocm_torch asks; under a pin, only the family.
    _pin = _explicit_rocm_torch_index_url()
    if _pin is not None:
        return _rocm_pin_family_mismatch(_pin, _version.lower())
    _tail_gfx, _, _tail_spoof, _tail_host = _runtime_gfx_target(_infer_linux_amd_gfx_arch())
    _tail_ver = _detect_rocm_version() or (0, 0)
    if _tail_spoof is not None:
        return True
    if _rocm_compat_reroute_pending(_tail_gfx, _tail_ver, _version.lower()):
        return True
    if _generic_rocm_bnb_floor_pending(_tail_gfx, _detect_rocm_version(), _version.lower()):
        return True
    return _rocm_torch_family_needs_repair(_tail_gfx, _detect_rocm_version(), _tail_host)


def _already_on_amd_arch_leaf(leaf: "str | None", installed_ver: str) -> bool:
    if _torch_below_211(installed_ver):
        return False
    _family = _installed_rocm_wheel_family() if _torch_requires_rocm_sdk() else None
    if _family is not None:
        return _family == (leaf or "").lower()
    _tag = re.search(r"\+rocm(\d+)\.(\d+)", installed_ver or "")
    return bool(_tag) and (int(_tag.group(1)), int(_tag.group(2))) >= _ROCM_ARCH_INDEX_FLOOR


def _rocm_compat_reroute_pending(
    runtime_gfx: "str | None", ver: "tuple[int, int]", installed_ver: str
) -> bool:
    if not runtime_gfx:
        return False
    if runtime_gfx in _AMD_ARCH_INDEX_FLOOR_GFX and _strix_needs_amd_arch_index(ver):
        return not _already_on_amd_arch_leaf(_GFX_TO_AMD_INDEX_ARCH.get(runtime_gfx), installed_ver)
    if _runtime_target_is_gfx906() and _gfx906_needs_legacy_index(ver):
        return _GFX906_LEGACY_TAG not in installed_ver
    return False


def _installed_generic_rocm_tag() -> "tuple[int, int] | None":
    _ran, _importable, _ver, _hip, _cuda = _probe_torch_runtime()
    if not (_ran and _importable):
        return None
    _m = re.search(r"\+rocm(\d+)\.(\d+)", (_ver or "").lower())
    return (int(_m.group(1)), int(_m.group(2))) if _m else None


def _generic_rocm_bnb_floor_pending(
    runtime_gfx: "str | None", host_ver: "tuple[int, int] | None", installed_ver: str
) -> bool:
    if (
        not runtime_gfx
        or runtime_gfx.lower() == "gfx906"
        or host_ver is None
        or _explicit_torch_index_url() is not None
    ):
        return False
    if _torch_requires_rocm_sdk():
        return False
    if _generic_pytorch_rocm_tag(host_ver) is None:
        return False
    _installed_match = re.search(r"\+rocm(\d+)\.(\d+)", (installed_ver or "").lower())
    if _installed_match is None:
        return False
    _installed_ver = (int(_installed_match.group(1)), int(_installed_match.group(2)))
    return _installed_ver < _GENERIC_ROCM_BNB_COMPAT_FLOOR


def _rocm_torch_family_needs_repair(
    runtime_gfx: "str | None",
    ver: "tuple[int, int] | None" = None,
    host_codes: "list[str] | None" = None,
) -> bool:
    """Mirrors _ensure_rocm_torch's checks: never promise a declined repair."""
    _owns_sdk = _torch_requires_rocm_sdk()
    _family = _installed_rocm_wheel_family() if _owns_sdk else None
    if _family is not None:
        _leaf = (_GFX_TO_AMD_INDEX_ARCH.get(runtime_gfx or "") or "").lower()
        if _family != _leaf:
            # Only if an index can serve the target on this host.
            return _gfx_route_on_host(runtime_gfx, host_codes)
        # These leaves have the _grouped_mm bug below torch 2.11.
        _ran, _importable, _ver, _hip, _cuda = _probe_torch_runtime()
        return _leaf in _ROCM_GFX_TORCH211_LEAVES and _torch_below_211(
            (_ver or "").lower() if (_ran and _importable) else ""
        )
    if _owns_sdk:
        return False
    _installed_tag = _installed_generic_rocm_tag() or ver
    return _generic_rocm_wheel_lacks_kernels(
        runtime_gfx, _installed_tag
    ) or _generic_only_target_below_floor(runtime_gfx, _installed_tag)


def _windows_forced_rocm_is_viable() -> bool:
    if not (_rocm_torch_explicitly_requested() and _has_usable_nvidia_gpu()):
        return False
    handover = _handover_torch_flavor_tag()
    if handover not in ("", "rocm"):
        return False
    gfx_arch = _detect_windows_gfx_arch()
    if not gfx_arch or _windows_rocm_index_url(gfx_arch) is None:
        return False
    return _windows_amd_hardware_is_corroborated() and (
        handover == "rocm" or not _keep_cuda_for_igpu(gfx_arch)
    )


def _windows_amd_hardware_is_corroborated() -> bool:
    """UNSLOTH_ROCM_GFX_ARCH names an arch, not a card: hide it while probing."""
    _override = os.environ.get("UNSLOTH_ROCM_GFX_ARCH")
    if not (_override or "").strip():
        return True
    os.environ.pop("UNSLOTH_ROCM_GFX_ARCH")
    try:
        if _detect_windows_gfx_arch():
            return True
    finally:
        os.environ["UNSLOTH_ROCM_GFX_ARCH"] = _override
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "@(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon' }).Count",
            ],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            timeout = 30,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:  # noqa: BLE001 - no answer is no evidence
        return False
    return result.returncode == 0 and result.stdout.decode(errors = "replace").strip() not in (
        "",
        "0",
    )


def _windows_rocm_device_packs_need_dependency_pass() -> bool:
    if not IS_WINDOWS or NO_TORCH or _TORCH_BACKEND in ("cuda", "cpu", "xpu"):
        return False
    try:
        if (
            _explicit_unknown_family_torch_index_url() is not None
            or _explicit_torch_index_is_unusable()
            or _explicit_rocm_torch_index_url() is not None
            or (_has_usable_nvidia_gpu() and not _rocm_torch_explicitly_requested())
        ):
            return False
        gfx_arch = _detect_windows_gfx_arch()
        if not gfx_arch or not _windows_routes_multiarch(gfx_arch):
            return False
        from importlib import metadata

        tag = metadata.version("torch").lower().rpartition("+")[2]
    except Exception:  # noqa: BLE001 - an unreadable host keeps the fast path
        return False
    if not tag.startswith("rocm"):
        return False
    return (
        tag in _ROCM_MULTIARCH_BROKEN_TAGS
        or not _multiarch_device_pack_installed(gfx_arch)
        or bool(_other_windows_cards_without_packs(gfx_arch))
    )


def _ensure_rocm_torch() -> "bool | None":
    global _rocm_windows_torch_installed
    if _TORCH_BACKEND in ("cuda", "cpu", "xpu"):
        return
    if _explicit_unknown_family_torch_index_url() is not None:
        return
    # An unusable pin stays authoritative: non-ROCm is not ours, ROCm is never re-probed.
    _pin_family = _explicit_torch_index_family() or ""
    _rocm_pin_unusable = _explicit_torch_index_is_unusable() and _is_pip_rocm_family_leaf(
        _pin_family
    )
    if _explicit_torch_index_is_unusable() and (IS_WINDOWS or not _rocm_pin_unusable):
        return
    # setup.ps1's marker cannot prove the device extra is still complete.
    if os.environ.get("UNSLOTH_ROCM_TORCH_INSTALLED") == "1":
        _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
        _torch_ok = _ran and _importable and (bool(_hip) or "rocm" in (_version or "").lower())
        if _torch_ok and IS_WINDOWS and _explicit_rocm_torch_index_url() is None:
            _marker_gfx = _detect_windows_gfx_arch()
            if _windows_routes_multiarch(_marker_gfx):
                _torch_ok = (
                    _multiarch_device_pack_installed(_marker_gfx)
                    and (_version or "").lower().rpartition("+")[2]
                    not in _ROCM_MULTIARCH_BROKEN_TAGS
                )
                if _torch_ok:
                    _install_packs_of_other_windows_cards(_marker_gfx)
        if _torch_ok:
            _rocm_windows_torch_installed = True
            return
    if IS_MACOS:
        return

    if IS_WINDOWS:
        _win_rocm_pin = _explicit_rocm_torch_index_url()
        if (
            _win_rocm_pin is None
            and _has_usable_nvidia_gpu()
            and not _windows_forced_rocm_is_viable()
        ):
            return
        gfx_arch = _detect_windows_gfx_arch()
        if not gfx_arch and _win_rocm_pin is None:
            return
        _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
        _torch_already_rocm = (
            _ran and _importable and (bool(_hip) or "rocm" in (_version or "").lower())
        )
        if (
            _torch_already_rocm
            and _win_rocm_pin is None
            and _windows_routes_multiarch(gfx_arch)
            and not _multiarch_device_pack_installed(gfx_arch)
        ):
            _safe_print(
                f"   installed ROCm torch has incomplete or mismatched {gfx_arch} device packs -- reinstalling from "
                "AMD's multi-arch index"
            )
            _torch_already_rocm = False
        if (
            _torch_already_rocm
            and _win_rocm_pin is None
            and _windows_routes_multiarch(gfx_arch)
            and (_version or "").lower().rpartition("+")[2] in _ROCM_MULTIARCH_BROKEN_TAGS
        ):
            _safe_print(
                f"   installed ROCm torch {_version} cannot run fused attention -- reinstalling "
                f"{_ROCM_MULTIARCH_TORCH_VERSION}+{_ROCM_MULTIARCH_TAG}"
            )
            _torch_already_rocm = False
        # Judge multi-arch by packs: migrated venvs keep orphaned family runtime.
        if (
            _torch_already_rocm
            and _win_rocm_pin is None
            and not _windows_routes_multiarch(gfx_arch)
        ):
            _want = (_GFX_TO_AMD_INDEX_ARCH.get(gfx_arch or "") or "").lower()
            _have = _installed_rocm_wheel_family()
            if _want and _have and _have != _want:
                _safe_print(
                    f"   installed ROCm torch is the {_have} build but {gfx_arch} needs "
                    f"{_want} -- reinstalling for this GPU"
                )
                _torch_already_rocm = False
        if not _torch_already_rocm:
            index_url = _win_rocm_pin or _windows_rocm_index_url(gfx_arch)
            if index_url is None:
                _safe_print(f"   No AMD Windows torch index for GPU arch {gfx_arch} -- skipping")
                return
            _safe_print(
                f"   {gfx_arch or 'pinned ROCm index'} (Windows) -- installing torch from "
                f"{_strip_index_url_credentials(index_url)}"
            )
            _torch_pkg, _vision_pkg, _audio_pkg = _windows_rocm_torch_pkg_specs_for(
                index_url, gfx_arch
            )
            _rocm_trio = [_torch_pkg, _vision_pkg, _audio_pkg]
            if _is_win_arm64_interpreter():
                _rocm_trio = [_torch_pkg, _vision_pkg]
            if _index_is_multiarch(index_url):
                # Not _bare_gfx(): a later local of that name shadows it (UnboundLocalError).
                _safe_print(
                    f"   {(gfx_arch or '').split(':')[0].lower()}: AMD's multi-arch index, pinned to "
                    f"{_ROCM_MULTIARCH_TORCH_VERSION}+{_ROCM_MULTIARCH_TAG} (torch, torchvision, torchaudio)"
                )
            # Nonfatal: --force-reinstall resolves before uninstall; a failed index keeps the build.
            if not pip_install_try(
                f"ROCm torch (Windows, {gfx_arch or 'pinned'})",
                "--force-reinstall",
                "--index-url",
                index_url,
                *_rocm_trio,
                constrain = False,
            ):
                _safe_print(
                    f"   Warning: AMD Windows ROCm torch install failed for {gfx_arch or 'the pinned index'}; "
                    "keeping the existing torch build. Re-run 'unsloth studio update' "
                    "later to retry ROCm."
                )
                return
        if _win_rocm_pin is None:
            _install_packs_of_other_windows_cards(gfx_arch)
        # No bitsandbytes on Windows: unsloth/bnb_shim replaces it.
        _rocm_windows_torch_installed = True
        return

    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return
    _rocm_pin = _explicit_rocm_torch_index_url()
    _rocm_pinned = _rocm_pin is not None or _rocm_pin_unusable
    # A stale UNSLOTH_ROCM_GFX_ARCH on Van Gogh would cycle ROCm -> CPU each update.
    if not _rocm_pinned and not IS_WINDOWS and _miscomputing_arch_host():
        _safe_print(
            "   This host has an AMD arch measured to compute incorrectly under ROCm "
            "(studio/ROCM_RDNA2_APU.md) -- keeping CPU torch.\n"
        )
        return
    _inferred_linux_gfx = (
        _infer_linux_amd_gfx_arch() if (not _rocm_pinned and not IS_WINDOWS) else None
    )
    if not _rocm_pinned:
        if _has_usable_nvidia_gpu() and (
            not _rocm_torch_explicitly_requested()
            or _explicit_cuda_torch_index_url() is not None
            or _explicit_cpu_torch_index_url() is not None
        ):
            return
        if not _has_rocm_gpu() and not _inferred_linux_gfx:
            return
        # A stale UNSLOTH_ROCM_GFX_ARCH can pass the check above with no AMD card.
        if (
            _rocm_torch_explicitly_requested()
            and _has_usable_nvidia_gpu()
            and not _forced_rocm_route_is_viable()
        ):
            return

    ver = _detect_rocm_version()
    if ver is None:
        _unknown_ver_gfx, _, _, _unknown_ver_host = _runtime_gfx_target(None)
        _uv_ran, _uv_imp, _uv_ver, _uv_hip, _uv_cuda = _probe_torch_runtime()
        _unknown_ver_torch = (_uv_ver or "").lower() if (_uv_ran and _uv_imp) else ""
        if (
            not _rocm_pinned
            and not _inferred_linux_gfx
            and not _generic_rocm_wheel_lacks_kernels(_unknown_ver_gfx)
            and not _rocm_torch_family_needs_repair(_unknown_ver_gfx, None, _unknown_ver_host)
            and not _rocm_compat_reroute_pending(_unknown_ver_gfx, (0, 0), _unknown_ver_torch)
        ):
            _safe_print("   ROCm detected but version unreadable -- skipping torch reinstall")
            return
        ver = (0, 0)

    _ran, _importable, _version, _hip, _cuda = _probe_torch_runtime()
    _installed_torch_ver = (_version or "").lower() if (_ran and _importable) else ""
    _hip_marker = ""
    if _ran and _importable:
        _hip_marker = _hip if _hip else ("rocm" if "rocm" in _installed_torch_ver else "")
    has_hip_torch = _hip_marker != ""

    _rocm_pin_mismatch = (
        _rocm_pin_family_mismatch(_rocm_pin or _pin_family, _installed_torch_ver)
        if (has_hip_torch and _rocm_pinned)
        else False
    )

    rocm_torch_ready = (
        has_hip_torch
        and not _rocm_pin_mismatch
        and not _wsl_rocm72_torch_unsafe(_installed_torch_ver)
    )

    # Like install.sh, infer gfx only if no GPU is enumerated (spares APU+dGPU) or env override is set.
    _gfx_override_env = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower()
    _inferred_arch_installed = False
    if (
        _inferred_linux_gfx
        and not has_hip_torch
        and not _rocm_pinned
        and (_gfx_override_env or not _has_rocm_gpu())
        and (
            _gfx_override_env
            or (_inferred_target := _runtime_gfx_target(_inferred_linux_gfx)[0]) is not None
        )
    ):
        if (
            not _gfx_override_env
            and _inferred_target != _inferred_linux_gfx
            and (
                _amd_arch_index_url(_inferred_target) is not None
                or _inferred_target in _GENERIC_WHEEL_GFX_MIN_ROCM
                or (
                    (_target_rocm := _detect_rocm_version()) is not None
                    and _generic_pytorch_rocm_tag(_target_rocm) is not None
                )
            )
        ):
            _inferred_linux_gfx = _inferred_target
        index_url = _amd_arch_index_url(_inferred_linux_gfx)
        if index_url is not None:
            # Bare arch: suffixed forms miss the specs table and _hsa_spoof_contradicts.
            _bare_gfx = (_inferred_linux_gfx or "").strip().lower().split(":")[0]
            _torch_pkg, _vision_pkg, _audio_pkg = _WINDOWS_ROCM_TORCH_PKG_SPECS.get(
                _bare_gfx, _ROCM_ARCH_INDEX_TORCH_PKG_SPEC
            )
            if index_url == _RX9000_INDEX_URL:
                _torch_pkg, _vision_pkg, _audio_pkg = _RX9000_TORCH_PKG_SPEC
            _safe_print(
                f"   {_inferred_linux_gfx} inferred (ROCm runtime not visible) -- "
                f"installing torch from {_strip_index_url_credentials(index_url)}\n"
                f"   AMD wheels bundle their own ROCm runtime; install the kernel stack "
                f"for native GPU compute.\n"
            )
            pip_install(
                f"ROCm torch (inferred {_inferred_linux_gfx})",
                "--force-reinstall",
                "--no-cache-dir",
                _torch_pkg,
                _vision_pkg,
                _audio_pkg,
                "--index-url",
                index_url,
                constrain = False,
            )
            rocm_torch_ready = True
            _inferred_arch_installed = True
            if _hsa_spoof_contradicts(_bare_gfx):
                _clear_confirmed_hsa_spoof(_bare_gfx)

    _gfx906_arch_override = (os.environ.get("UNSLOTH_ROCM_GFX_ARCH") or "").strip().lower().split(
        ":"
    )[0] == "gfx906"

    # Strix needs AMD's per-gfx index: generic wheels segfault in _grouped_mm.
    _arch_index_url: "str | None" = None
    _arch_index_pkgs: "tuple[str, str, str] | None" = None
    _runtime_gfx: "str | None" = None
    if not _rocm_pinned and not _gfx906_arch_override and not _inferred_arch_installed:
        _runtime_gfx, gfx_codes, _physical_gfx, _host_codes = _runtime_gfx_target(
            _inferred_linux_gfx
        )
        if _runtime_gfx in _ROCM_MISCOMPUTING_GFX:
            # Only declines install; _ensure_cpu_torch decides on removing existing ROCm.
            _safe_print(
                f"   {_runtime_gfx} computes incorrect results under ROCm "
                f"(studio/ROCM_RDNA2_APU.md) -- not installing ROCm torch for it.\n"
            )
            return
        _uncovered = _linux_host_only_uncovered_amd(gfx_codes, _host_codes)
        if _uncovered and not rocm_torch_ready:
            _safe_print(
                f"   AMD {_uncovered}: no ROCm PyTorch wheel Unsloth installs carries kernels for "
                f"this GPU -- not installing ROCm torch for it.\n"
            )
            if _uncovered == "gfx90c":
                _safe_print(f"   {_GFX90C_OVERRIDE_HINT}\n")
            return
        _strix_gfx = _AMD_ARCH_INDEX_FLOOR_GFX
        _detected_strix = (
            _strix_gfx.intersection(gfx_codes) if _strix_needs_amd_arch_index(ver) else set()
        )
        if _detected_strix:
            if _runtime_gfx in _strix_gfx and _already_on_amd_arch_leaf(
                _GFX_TO_AMD_INDEX_ARCH.get(_runtime_gfx), _installed_torch_ver
            ):
                _safe_print(
                    f"   torch already runs on the AMD {_runtime_gfx} wheels; keeping it.\n"
                )
                if _physical_gfx is not None:
                    _clear_confirmed_hsa_spoof(_runtime_gfx)
            elif _runtime_gfx in _strix_gfx:
                _selected_gfx = _runtime_gfx
                _arch_index_url = _amd_arch_index_url(_selected_gfx)
                _arch_index_pkgs = (
                    "torch>=2.11.0,<2.12.0",
                    "torchvision>=0.26.0,<0.27.0",
                    "torchaudio>=2.11.0,<2.12.0",
                )
                _safe_print(
                    f"   {_selected_gfx} is the runtime target with ROCm "
                    f"{ver[0]}.{ver[1]}.\n"
                    f"   Routing torch install to AMD's arch-specific index\n"
                    f"   ({_strip_index_url_credentials(_arch_index_url)}) which serves torch\n"
                    f"   2.11 for ROCm 7.13 or newer with AMD's fixes for this GPU (the generic\n"
                    f"   pytorch.org wheels below 7.13 lack them).\n"
                )
                # Clear spoof only for per-gfx wheels; generic paths need it for kernels.
                if _physical_gfx is not None:
                    _clear_confirmed_hsa_spoof(_selected_gfx)
            else:
                _gfx_str = ", ".join(sorted(_detected_strix))
                _selector = (
                    "HIP_VISIBLE_DEVICES" if _visible_devices_pinned() else "the discrete GPU"
                )
                _safe_print(
                    f"   AMD per-gfx GPU ({_gfx_str}) present but {_selector} "
                    f"selects another runtime target ({_runtime_gfx});\n"
                    f"   skipping AMD per-gfx index override.\n"
                )

        if _arch_index_url is None:
            _kernel_ver = (
                has_hip_torch and not _torch_requires_rocm_sdk() and _installed_generic_rocm_tag()
            ) or ver
            _missing_kernels = {
                g for g in gfx_codes if _generic_rocm_wheel_lacks_kernels(g, _kernel_ver)
            }
            _runtime_leaf = _GFX_TO_AMD_INDEX_ARCH.get(_runtime_gfx or "")
            _below_floor_on_leaf = (
                _runtime_leaf is not None
                and _runtime_leaf.lower() in _ROCM_GFX_TORCH211_LEAVES
                and has_hip_torch
                and _torch_requires_rocm_sdk()
                and _installed_rocm_wheel_family() == _runtime_leaf.lower()
                and _torch_below_211(_installed_torch_ver)
            )
            if _missing_kernels or _below_floor_on_leaf:
                _leaf = (
                    _runtime_leaf
                    if (
                        _generic_rocm_wheel_lacks_kernels(_runtime_gfx, _kernel_ver)
                        or _below_floor_on_leaf
                    )
                    else None
                )
                _already_on_leaf = (
                    _leaf is not None
                    and has_hip_torch
                    and _torch_requires_rocm_sdk()
                    and _installed_rocm_wheel_family() == _leaf.lower()
                    and not (
                        _leaf.lower() in _ROCM_GFX_TORCH211_LEAVES
                        and _torch_below_211(_installed_torch_ver)
                    )
                )
                if _already_on_leaf:
                    _safe_print(
                        f"   torch already runs on the {_leaf} wheels {_runtime_gfx} needs; "
                        f"keeping it.\n"
                    )
                    if _physical_gfx is not None:
                        _clear_confirmed_hsa_spoof(_runtime_gfx)
                elif _leaf is not None:
                    _arch_index_url = _amd_arch_index_url(_runtime_gfx)
                    _arch_index_pkgs = (
                        _ROCM_TORCH211_PKG_SPEC
                        if _leaf.lower() in _ROCM_GFX_TORCH211_LEAVES
                        else _ROCM_ARCH_INDEX_TORCH_PKG_SPEC
                    )
                    _safe_print(
                        f"   {_runtime_gfx} is the runtime target, and no pytorch.org ROCm wheel\n"
                        f"   carries kernels for it -- torch would load but fault on its first\n"
                        f"   GPU operation. Routing the torch install to AMD's arch-specific\n"
                        f"   index, which does:\n"
                        f"   {_strip_index_url_credentials(_arch_index_url)}\n"
                    )
                    if _physical_gfx is not None:
                        _clear_confirmed_hsa_spoof(_runtime_gfx)
                else:
                    _gfx_str = ", ".join(sorted(_missing_kernels))
                    _safe_print(
                        f"   GPU without generic-wheel kernels ({_gfx_str}) present, but the\n"
                        f"   selected runtime target is {_runtime_gfx}; keeping the generic index.\n"
                    )
            elif (
                _physical_gfx is not None
                and _runtime_leaf is not None
                and has_hip_torch
                and _torch_requires_rocm_sdk()
                and _installed_rocm_wheel_family() == _runtime_leaf.lower()
            ):
                _clear_confirmed_hsa_spoof(_runtime_gfx)

        if _arch_index_url is None and rocm_torch_ready and _runtime_gfx is not None:
            _have = _installed_rocm_wheel_family() if _torch_requires_rocm_sdk() else None
            _want = (_GFX_TO_AMD_INDEX_ARCH.get(_runtime_gfx) or "").lower()
            # Demote only with a route: gfx1010 lacks an index; mixed gfx906 hosts have none.
            if (
                _have is not None
                and _have != _want
                and _gfx_route_on_host(_runtime_gfx, _host_codes)
            ):
                _safe_print(
                    f"   installed ROCm torch is the {_have} build, which carries no\n"
                    f"   {_runtime_gfx} kernels -- reinstalling for this GPU.\n"
                )
                rocm_torch_ready = False
                _tag = _generic_pytorch_rocm_tag(ver)
                if _want:
                    if _tag is None:
                        _arch_index_url = _amd_arch_index_url(_runtime_gfx)
                        if _arch_index_url is not None:
                            _arch_index_pkgs = (
                                _ROCM_TORCH211_PKG_SPEC
                                if _want in _ROCM_GFX_TORCH211_LEAVES
                                else _ROCM_ARCH_INDEX_TORCH_PKG_SPEC
                            )
                elif _runtime_gfx in _GENERIC_ROCM_WHEEL_GFX and (
                    _tag is None or _generic_tag_lacks_kernels(_runtime_gfx, ver)
                ):
                    ver = max(_ROCM_TORCH_INDEX)
            elif _have is None and _generic_only_target_below_floor(
                _runtime_gfx, _installed_generic_rocm_tag() or ver
            ):
                _safe_print(
                    f"   installed ROCm torch is a generic build whose own tag predates\n"
                    f"   {_runtime_gfx} -- reinstalling from an index that carries it.\n"
                )
                rocm_torch_ready = False

        if (
            _arch_index_url is None
            and not rocm_torch_ready
            and _runtime_gfx in _GENERIC_ROCM_WHEEL_GFX
            and _generic_tag_lacks_kernels(_runtime_gfx, ver)
        ):
            ver = max(_ROCM_TORCH_INDEX)

    _runtime_is_gfx906 = _runtime_target_is_gfx906()
    # Must follow per-arch and kernel routing; not for pins or gfx906.
    if (
        rocm_torch_ready
        and _rocm_pin is None
        and not _inferred_arch_installed
        and _arch_index_url is None
        and not _runtime_is_gfx906
        and _generic_rocm_bnb_floor_pending(_runtime_gfx, ver, _installed_torch_ver)
    ):
        _safe_print(
            "   installed generic ROCm torch is below the rocm6.4 bitsandbytes ABI floor "
            "-- reinstalling from the compatible generic index."
        )
        rocm_torch_ready = False
    _gfx906_override = (
        _runtime_is_gfx906
        and _gfx906_needs_legacy_index(ver)
        and not _rocm_pinned
        and _arch_index_url is None
    )
    if _gfx906_override:
        _safe_print(
            f"   gfx906 (MI50 / Radeon VII / Vega 20) is the runtime target with ROCm "
            f"{ver[0]}.{ver[1]}.\n"
            f"   Routing torch install to the {_GFX906_LEGACY_TAG} index: the last wheel\n"
            f"   family that runs on gfx906 (newer rocm wheels ship without gfx906 BLAS\n"
            f"   kernels and fail at first use). gfx906 is a community-maintained legacy\n"
            f"   path: 16-bit LoRA and full finetuning work; bitsandbytes 4-bit QLoRA\n"
            f"   requires a source build of bitsandbytes for gfx906 (see unsloth.ai/docs/get-started/install/amd).\n"
        )

    # Even with HIP torch: these wheels repair the broken hip 7.1 combo.
    if _arch_index_url is not None and _arch_index_pkgs is not None:
        index_url = _arch_index_url
        _torch_pkg, _vision_pkg, _audio_pkg = _arch_index_pkgs
        if index_url == _RX9000_INDEX_URL:
            _torch_pkg, _vision_pkg, _audio_pkg = _RX9000_TORCH_PKG_SPEC
        _safe_print(
            f"   AMD per-gfx index override -- installing torch from "
            f"{_strip_index_url_credentials(index_url)}"
        )
        pip_install(
            f"ROCm torch (AMD per-gfx index, {_torch_index_leaf(index_url)})",
            "--force-reinstall",
            "--no-cache-dir",
            _torch_pkg,
            _vision_pkg,
            _audio_pkg,
            "--index-url",
            index_url,
            constrain = False,
        )
        rocm_torch_ready = True
    elif _gfx906_override and _GFX906_LEGACY_TAG not in _installed_torch_ver:
        index_url = _pytorch_whl_leaf_url(_GFX906_LEGACY_TAG)
        if index_url is None:
            return False
        _torch_pkg, _vision_pkg, _audio_pkg = _ROCM_TORCH_PKG_SPECS["_default"]
        _safe_print(
            f"   gfx906 legacy override -- installing torch from "
            f"{_strip_index_url_credentials(index_url)}"
        )
        pip_install(
            f"ROCm torch (gfx906, {_GFX906_LEGACY_TAG})",
            "--force-reinstall",
            "--no-cache-dir",
            _torch_pkg,
            _vision_pkg,
            _audio_pkg,
            "--index-url",
            index_url,
            constrain = False,
        )
        rocm_torch_ready = True
    elif not rocm_torch_ready:
        _override_idx = _explicit_rocm_torch_index_url()
        if _override_idx is not None:
            index_url = _override_idx
            tag = _torch_index_leaf(index_url)
        elif _rocm_pin_unusable:
            tag = _pin_family
        else:
            # No ABI floor for gfx906: rocm6.4 lacks its BLAS kernels.
            _bnb_floor_target = (
                bool(_runtime_gfx) and _runtime_gfx.lower() != "gfx906" and not _runtime_is_gfx906
            )
            tag = (
                _automatic_generic_pytorch_rocm_tag(ver)
                if _bnb_floor_target
                else _generic_pytorch_rocm_tag(ver)
            )
        if tag is None:
            _safe_print(
                f"   No PyTorch wheel for ROCm {ver[0]}.{ver[1]} -- skipping torch reinstall"
            )
        else:
            if _override_idx is None:
                index_url = _pytorch_whl_leaf_url(tag)
                if index_url is None:
                    return False
            _safe_print(
                f"   ROCm torch -- installing from {_strip_index_url_credentials(index_url)}"
            )
            # Only _grouped_mm-bug arches take 2.11; matches install.ps1 / setup.ps1.
            if tag in _ROCM_GFX_TORCH211_LEAVES:
                _torch_pkg, _vision_pkg, _audio_pkg = _ROCM_TORCH211_PKG_SPEC
            elif tag.startswith("gfx"):
                _torch_pkg, _vision_pkg, _audio_pkg = _ROCM_TORCH_PKG_SPECS["_default"]
            elif tag == "rocm7.2" and _is_wsl():
                _torch_pkg, _vision_pkg, _audio_pkg = _ROCM_TORCH211_PKG_SPEC
            else:
                _torch_pkg, _vision_pkg, _audio_pkg = _ROCM_TORCH_PKG_SPECS.get(
                    tag, _ROCM_TORCH_PKG_SPECS["_default"]
                )
            pip_install(
                f"ROCm torch ({tag})",
                "--force-reinstall",
                "--no-cache-dir",
                _torch_pkg,
                _vision_pkg,
                _audio_pkg,
                "--index-url",
                index_url,
                constrain = False,
            )
            rocm_torch_ready = True

    # Reinstalling prebuilt bnb would clobber a source build on gfx906.
    if rocm_torch_ready and _runtime_is_gfx906:
        _safe_print(
            _dim(
                "   gfx906: skipping prebuilt bitsandbytes (no gfx906 kernels). "
                "Build bitsandbytes from source for 4-bit QLoRA -- "
                "see unsloth.ai/docs/get-started/install/amd."
            )
        )
        if _GFX906_BNB_ABSENT_BEFORE_BASE and _bitsandbytes_installed():
            _safe_print(_dim("   gfx906: removing generic bitsandbytes pulled in as a dependency"))
            _count_install_action()
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "bitsandbytes"],
                capture_output = True,
            )
    elif rocm_torch_ready:
        if _bnb_rocm_install_is_current():
            _safe_print(_dim("   bitsandbytes (AMD) is already current -- keeping it"))
        else:
            pip_install(
                "bitsandbytes (AMD)",
                "--force-reinstall",
                "--no-cache-dir",
                "--no-deps",
                _BNB_ROCM_PYPI_FALLBACK,
                constrain = False,
            )
            _record_bnb_rocm_provenance()
        if not _bnb_rocm_arch_has_binary():
            _safe_print(
                _red(
                    "   aarch64: bitsandbytes ships no ROCm kernels on this arch; "
                    "4-bit QLoRA needs a source build -- "
                    "https://unsloth.ai/docs/get-started/install/amd"
                )
            )


def _windows_hidden_subprocess_kwargs() -> dict[str, object]:
    if not IS_WINDOWS:
        return {}

    kwargs: dict[str, object] = {}
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        kwargs["creationflags"] = create_no_window

    startupinfo_factory = getattr(subprocess, "STARTUPINFO", None)
    startf_use_showwindow = getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    sw_hide = getattr(subprocess, "SW_HIDE", 0)
    if startupinfo_factory is not None and startf_use_showwindow:
        startupinfo = startupinfo_factory()
        startupinfo.dwFlags |= startf_use_showwindow
        startupinfo.wShowWindow = sw_hide
        kwargs["startupinfo"] = startupinfo

    return kwargs


def _infer_no_torch() -> bool:
    """Must run at import, before the manifest is dropped."""
    env = os.environ.get("UNSLOTH_NO_TORCH")
    if env is not None and env.strip():
        return env.strip().lower() in install_manifest.NO_TORCH_TRUTHY
    recorded = install_manifest.recorded_no_torch()
    if recorded is not None:
        return recorded
    return IS_MAC_INTEL


NO_TORCH = _infer_no_torch()

# Read before install_python_stack() drops the manifest.
_RECORDED_TORCH_TAG = install_manifest.recorded_torch_flavor()
_RECORDED_ROCM_TORCH_REQUESTED = install_manifest.recorded_rocm_torch_requested()
_KEEPING_RECORDED_ROCM_TORCH = (
    "   keeping ROCm torch (UNSLOTH_FORCE_ROCM_TORCH=1 from an earlier run; =0 to switch back)"
)
_RECORDED_TORCH_TAG_PINNED = install_manifest.recorded_torch_flavor_was_pinned()
_XPU_MOVE_TRIED = (install_manifest.read_manifest() or {}).get(_XPU_MOVE_TRIED_KEY)
# The pass that this file finishes deleted the manifest before it replaced the installer.
_RERUN_KEPT_CPU_ENV = "UNSLOTH_INSTALLER_KEPT_CPU_TORCH"
_RERUN_XPU_TRIED_ENV = "UNSLOTH_INSTALLER_XPU_MOVE_TRIED"
if install_manifest.read_manifest() is None:
    _XPU_MOVE_TRIED = os.environ.get(_RERUN_XPU_TRIED_ENV) or None
    if os.environ.get(_RERUN_KEPT_CPU_ENV) == "1":
        _RECORDED_TORCH_TAG, _RECORDED_TORCH_TAG_PINNED = "cpu", True

# Set by install.sh; empty (standalone `studio update`) re-detects.
_TORCH_BACKEND: str = os.environ.get("UNSLOTH_TORCH_BACKEND", "").lower()
if not _TORCH_BACKEND:
    _idx_override = (
        os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip()
        or os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip()
    )
    _idx_leaf = _torch_index_leaf(_idx_override)
    if _idx_leaf.startswith(("rocm", "gfx")):
        _TORCH_BACKEND = "rocm"
    elif _idx_leaf == "cpu":
        _TORCH_BACKEND = "cpu"
    elif _idx_leaf == "xpu":
        _TORCH_BACKEND = "xpu"
    elif _is_cuda_family_leaf(_idx_leaf):
        # /current and /custom are not CUDA.
        _TORCH_BACKEND = "cuda"


# Quoted only: a non-ROCm build writes `hip: Optional[str] = None`.
_TORCH_VERSION_PY_HIP_RE = re.compile(r"""^hip\s*(?::[^=]*)?=\s*['"]([^'"]*)['"]""", re.MULTILINE)


def _torch_hip_version_on_disk() -> str:
    try:
        importlib.invalidate_caches()
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return ""
    if spec is None or not spec.origin:
        return ""
    try:
        text = (
            Path(spec.origin).with_name("version.py").read_text(encoding = "utf-8", errors = "replace")
        )
    except OSError:
        return ""
    match = _TORCH_VERSION_PY_HIP_RE.search(text)
    return match.group(1) if match else ""


def _installed_torch_is_windows_rocm_cheap() -> bool:
    """Never runs `import torch`: the probe can stall before progress shows."""
    if not IS_WINDOWS:
        return False
    if _TORCH_RUNTIME_PROBE is not None:
        return _installed_torch_is_windows_rocm()
    if _torch_hip_version_on_disk():
        return True
    return "rocm" in _installed_torch_version_label().lower()


def _torch_step_label(suffix: str) -> str:
    backend = _TORCH_BACKEND
    if not backend:
        if _has_usable_nvidia_gpu():
            backend = "cuda"
        # AMD's bundled-runtime wheels ship no rocminfo or amd-smi.
        elif _has_rocm_gpu() or _installed_torch_is_windows_rocm_cheap():
            backend = "rocm"
        else:
            backend = "cpu"
    return f"torch {suffix} ({backend})"


VERBOSE: bool = os.environ.get("UNSLOTH_VERBOSE", "0") == "1"

# Update _TOTAL when install_python_stack() steps change.
_STEP: int = 0
_TOTAL: int = 0
_PROGRESS_LINE_ACTIVE: bool = False

SCRIPT_DIR = Path(__file__).resolve().parent
REQ_ROOT = SCRIPT_DIR / "backend" / "requirements"
SINGLE_ENV = REQ_ROOT / "single-env"
CONSTRAINTS = SINGLE_ENV / "constraints.txt"
LOCAL_DD_UNSTRUCTURED_PLUGIN = (
    SCRIPT_DIR / "backend" / "plugins" / "data-designer-unstructured-seed"
)
LOCAL_DD_GITHUB_PLUGIN = SCRIPT_DIR / "backend" / "plugins" / "data-designer-github-repo-seed"

# uv splits UV_OVERRIDE at spaces.
_MLX_OVERRIDES = SINGLE_ENV / "overrides-darwin-arm64.txt"
if IS_MAC_ARM and _MLX_OVERRIDES.is_file() and "UV_OVERRIDE" not in os.environ:
    os.environ["UV_OVERRIDE"] = _uv_safe_path(_MLX_OVERRIDES)
_NO_MLX_OVERRIDES = SINGLE_ENV / "overrides-darwin-arm64-no-mlx.txt"
if IS_MAC_ARM and not _mlx_pins_are_installable() and _NO_MLX_OVERRIDES.is_file():
    os.environ["UV_OVERRIDE"] = " ".join(
        filter(None, (os.environ.get("UV_OVERRIDE"), _uv_safe_path(_NO_MLX_OVERRIDES)))
    )
_WINDOWS_OVERRIDES = SINGLE_ENV / "overrides-win32.txt"
if IS_WINDOWS and _WINDOWS_OVERRIDES.is_file():
    _path = _uv_safe_path(_WINDOWS_OVERRIDES)
    # uv reads a path with a space as two files.
    if not re.search(r"\s", _path):
        os.environ["UV_OVERRIDE"] = " ".join(filter(None, (os.environ.get("UV_OVERRIDE"), _path)))

_UNICODE_TO_ASCII: dict[str, str] = {
    "\u2705": "[OK]",  # ✅
    "\u274c": "[FAIL]",  # ❌
    "\u26a0\ufe0f": "[!]",  # ⚠️  (warning + variation selector)
    "\u26a0": "[!]",  # ⚠  (warning without variation selector)
}


def _safe_print(*args: object, **kwargs: object) -> None:
    _end_progress_line()
    try:
        print(*args, **kwargs)
    except OSError:
        return
    except UnicodeEncodeError:
        text = " ".join(str(a) for a in args)
        for uni, ascii_alt in _UNICODE_TO_ASCII.items():
            text = text.replace(uni, ascii_alt)
        print(
            text.encode(sys.stdout.encoding or "ascii", errors = "replace").decode(
                sys.stdout.encoding or "ascii", errors = "replace"
            ),
            **kwargs,
        )


def _stdout_supports_color() -> bool:
    if os.environ.get("NO_COLOR", "").strip():
        return False
    if os.environ.get("FORCE_COLOR", "").strip():
        return True
    try:
        if not sys.stdout.isatty():
            return False
    except (AttributeError, OSError, ValueError):
        return False
    if IS_WINDOWS:
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            kernel32.GetConsoleMode(handle, ctypes.byref(mode))
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except (ImportError, AttributeError, OSError):
            return False
    return True


_HAS_COLOR = _stdout_supports_color()


_LABEL = "deps"
_COL = 15
_INDENT = 2


def _green(msg: str) -> str:
    return f"\033[38;5;108m{msg}\033[0m" if _HAS_COLOR else msg


def _warn(msg: str) -> str:
    return f"\033[38;5;136m{msg}\033[0m" if _HAS_COLOR else msg


def _red(msg: str) -> str:
    return f"\033[91m{msg}\033[0m" if _HAS_COLOR else msg


def _dim(msg: str) -> str:
    return f"\033[38;5;245m{msg}\033[0m" if _HAS_COLOR else msg


def _title(msg: str) -> str:
    return f"\033[38;5;150m{msg}\033[0m" if _HAS_COLOR else msg


_RULE = "\u2500" * 52


def _end_progress_line() -> None:
    global _PROGRESS_LINE_ACTIVE
    if not _PROGRESS_LINE_ACTIVE or VERBOSE:
        return
    try:
        sys.stdout.write("\n")
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError):
        pass
    _PROGRESS_LINE_ACTIVE = False


def _note(message: str, color_fn = None) -> None:
    if color_fn is None:
        color_fn = _dim
    prefix = "   " if VERBOSE else " " * (_INDENT + _COL)
    wrap_width = max(24, shutil.get_terminal_size((100, 20)).columns - len(prefix))
    lines = textwrap.wrap(
        message,
        width = wrap_width,
        break_long_words = False,
        break_on_hyphens = False,
    ) or [""]
    for line in lines:
        _safe_print(f"{prefix}{color_fn(line)}")


def _step(
    label: str,
    value: str,
    color_fn = None,
) -> None:
    if color_fn is None:
        color_fn = _green
    padded = label[:_COL]
    plain_prefix_width = _INDENT + _COL
    prefix = f"{' ' * _INDENT}{_dim(padded)}{' ' * (_COL - len(padded))}"
    wrap_width = max(
        24,
        shutil.get_terminal_size((100, 20)).columns - plain_prefix_width,
    )
    lines = textwrap.wrap(
        value,
        width = wrap_width,
        break_long_words = False,
        break_on_hyphens = False,
    ) or [""]
    _safe_print(f"{prefix}{color_fn(lines[0])}")
    continuation_prefix = " " * plain_prefix_width
    for line in lines[1:]:
        _safe_print(f"{continuation_prefix}{color_fn(line)}")


def _progress(label: str) -> None:
    global _STEP
    _STEP += 1
    if VERBOSE:
        return
    _draw_progress(label, end = "\n" if _STEP >= _TOTAL else "")


def _draw_progress(label: str, end: str = "") -> None:
    global _PROGRESS_LINE_ACTIVE
    width = 20
    filled = int(width * _STEP / _TOTAL)
    bar = "=" * filled + "-" * (width - filled)
    pad = " " * (_COL - len(_LABEL))
    try:
        sys.stdout.write(f"\r  {_dim(_LABEL)}{pad}[{bar}] {_STEP:2}/{_TOTAL}  {label:<20}{end}")
        sys.stdout.flush()
        _PROGRESS_LINE_ACTIVE = end == ""
    except OSError:
        pass


def _stdout_is_tty() -> bool:
    try:
        return sys.stdout.isatty()
    except (AttributeError, OSError, ValueError):
        return False


_HEARTBEAT_NOTE_SECONDS = 60
_HEARTBEAT_TICK_SECONDS = 1
_HEARTBEAT_WIDTH = 30


@contextlib.contextmanager
def _install_heartbeat(label: str):
    in_place = not VERBOSE and _PROGRESS_LINE_ACTIVE and _stdout_is_tty()
    done = threading.Event()
    started = time.monotonic()

    def beat() -> None:
        interval = _HEARTBEAT_TICK_SECONDS if in_place else _HEARTBEAT_NOTE_SECONDS
        while not done.wait(interval):
            minutes, seconds = divmod(int(time.monotonic() - started), 60)
            if not in_place:
                _note(f"still installing {label} ({minutes} min)")
                sys.stdout.flush()
            elif _PROGRESS_LINE_ACTIVE:
                _draw_progress(f"{f'{label} {minutes}:{seconds:02d}':<{_HEARTBEAT_WIDTH}}")

    thread = threading.Thread(target = beat, daemon = True, name = f"{label}-heartbeat")
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout = 2)
        if in_place and _PROGRESS_LINE_ACTIVE:
            _draw_progress(f"{label:<{_HEARTBEAT_WIDTH}}")


_ENV_FOR_CMD = object()


def run(
    label: str,
    cmd: list[str],
    *,
    quiet: bool = True,
    check: bool = True,
    env: "dict[str, str] | None | object" = _ENV_FOR_CMD,
) -> subprocess.CompletedProcess[bytes]:
    if VERBOSE:
        _step(_LABEL, f"{label}...", _dim)
    result = subprocess.run(
        cmd,
        stdout = subprocess.PIPE if quiet else None,
        stderr = subprocess.STDOUT if quiet else None,
        env = _install_env_for_cmd(cmd) if env is _ENV_FOR_CMD else env,
        **_windows_hidden_subprocess_kwargs(),
    )
    if result.returncode != 0:
        if not check:
            return result
        _report_failed_command(label, result)
    return result


# Line 1 of install.ps1's generated overrides file; setup.ps1's merge copies it first.
WOA_OVERRIDES_HEADER = "# Generated by install.ps1 for Windows on ARM"


def _woa_overrides_are_load_bearing() -> bool:
    """On win_arm64 pip silently mis-resolves without install.ps1's UV_OVERRIDE file."""
    if not _is_win_arm64_interpreter():
        return False
    for path in os.environ.get("UV_OVERRIDE", "").split():
        try:
            with open(path, encoding = "utf-8", errors = "replace") as handle:
                first = handle.readline()
        except OSError:
            continue
        if first.lstrip("\ufeff").startswith(WOA_OVERRIDES_HEADER):
            return True
    return False


def _report_failed_command(label: str, result: subprocess.CompletedProcess[bytes]) -> None:
    _step("error", f"{label} failed (exit code {result.returncode})", _red)
    if result.stdout:
        # Redact: a pinned --index-url may carry credentials.
        _safe_print(_redact_install_output(result.stdout))
    sys.exit(result.returncode)


_NO_RECORD_MARKER = "no RECORD file was found"
_CANNOT_UNINSTALL_RE = re.compile(r"Cannot uninstall ([A-Za-z0-9][A-Za-z0-9._-]*)")


def _canonical_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _purge_recordless_distributions(output: "bytes | str | None") -> list[str]:
    """Drop only RECORD-less metadata: pip's --ignore-installed hint silently skips real upgrades."""
    if not output:
        return []
    text = output.decode("utf-8", "replace") if isinstance(output, bytes) else output
    # Require both halves: the marker alone is in unrelated advice.
    if _NO_RECORD_MARKER not in text:
        return []
    blocked = {_canonical_dist_name(n) for n in _CANNOT_UNINSTALL_RE.findall(text)}
    if not blocked:
        return []
    site_packages = sysconfig.get_path("purelib")
    if not site_packages:
        return []
    cleared: list[str] = []
    for dist_info in sorted(Path(site_packages).glob("*.dist-info")):
        if _canonical_dist_name(dist_info.name.split("-", 1)[0]) not in blocked:
            continue
        if (dist_info / "RECORD").is_file():
            continue
        try:
            shutil.rmtree(dist_info)
        except OSError:
            continue
        # Counted here so no-purge keeps the cached constraint answer.
        _count_install_action()
        cleared.append(dist_info.name)
    return cleared


WINDOWS_SKIP_PACKAGES = {"triton_kernels"}

# Lowercase only: _filter_requirements compares lowercased lines.
WINDOWS_ARM64_SKIP_PACKAGES = {
    "mecab",
    "sqlite-vec",
    "tiktoken",
    "librosa",
    "openai-whisper",
    "hf_transfer",
    "xformers",
}


def _wheel_matches_interpreter(filename: str) -> bool:
    stem = filename[:-4] if filename.lower().endswith(".whl") else filename
    parts = stem.split("-")
    if len(parts) < 5:
        return False
    py_tags, abi_tags, plat_tags = (set(field.split(".")) for field in parts[-3:])
    this_platform = (sysconfig.get_platform() or "").replace("-", "_").replace(".", "_").lower()
    if "any" not in plat_tags and this_platform not in plat_tags:
        return False
    major, minor = sys.version_info[:2]
    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    this_cpython = f"cp{major}{minor}"
    this_abi = f"{this_cpython}t" if free_threaded else this_cpython
    for py_tag in py_tags:
        for abi_tag in abi_tags:
            # abi3 excluded HERE too: this branch shadows the one below (CPython #111506).
            if py_tag == this_cpython and (
                abi_tag in ("none", this_abi) or (abi_tag == "abi3" and not free_threaded)
            ):
                return True
            if abi_tag == "none":
                pure = re.fullmatch(r"py(\d)(\d*)", py_tag)
                if pure and int(pure.group(1)) == major and int(pure.group(2) or 0) <= minor:
                    return True
            elif abi_tag == "abi3" and not free_threaded:
                stable = re.fullmatch(r"cp(\d)(\d+)", py_tag)
                if stable and int(stable.group(1)) == major and 2 <= int(stable.group(2)) <= minor:
                    return True
    return False


@functools.lru_cache(maxsize = 1)
def _find_links_wheel_versions() -> "dict[str, frozenset[str]]":
    versions: "dict[str, set[str]]" = {}
    # UV_FIND_LINKS only: uv does not consume PIP_FIND_LINKS.
    for value, separator in ((os.environ.get("UV_FIND_LINKS"), ","),):
        for entry in re.split(separator, value or ""):
            entry = entry.strip().strip('"')
            if not entry or "://" in entry:
                continue
            try:
                for wheel in Path(entry).glob("*.whl"):
                    if not _wheel_matches_interpreter(wheel.name):
                        continue
                    fields = wheel.name[:-4].split("-")
                    if len(fields) < 5:
                        continue
                    name = _canonical_dist_name(fields[0])
                    versions.setdefault(name, set()).add(fields[1])
            except OSError:
                continue
    return {name: frozenset(vers) for name, vers in versions.items()}


def _find_links_wheel_names() -> frozenset[str]:
    return frozenset(_find_links_wheel_versions())


_find_links_wheel_names.cache_clear = _find_links_wheel_versions.cache_clear  # type: ignore[attr-defined]


def _parse_release(version: str) -> "tuple[int, ...] | None":
    match = re.match(r"^\s*v?(\d+(?:\.\d+)*)", version or "")
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _version_satisfies(version: str, specifier: str) -> "bool | None":
    specifier = (specifier or "").strip()
    if not specifier:
        return True
    for module_name in ("packaging.specifiers", "pip._vendor.packaging.specifiers"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        try:
            spec_set = module.SpecifierSet(specifier)
            # Prereleases off unless specifier names one; packaging's default admits 0.13.0rc1.
            return bool(spec_set.contains(version, prereleases = bool(spec_set.prereleases)))
        except Exception:
            break
    if not re.fullmatch(r"\s*v?\d+(?:\.\d+)*\s*", version or ""):
        return False
    got = _parse_release(version)
    # A "!" outside "!=" is a PEP 440 epoch, which _parse_release does not model.
    if got is None or "!" in (version or "") or "!" in specifier.replace("!=", ""):
        return None
    for clause in specifier.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.fullmatch(r"(==|!=|>=|<=|~=|>|<)\s*([^\s]+)", clause)
        if not match:
            return None
        op, want_raw = match.group(1), match.group(2).rstrip(".*")
        wildcard = match.group(2).endswith(".*")
        want = _parse_release(want_raw)
        if want is None:
            return None
        width = max(len(got), len(want))
        lhs = got + (0,) * (width - len(got))
        rhs = want + (0,) * (width - len(want))
        if wildcard:
            prefix = got[: len(want)] + (0,) * max(0, len(want) - len(got))
            ok = prefix == want
            if op == "==":
                pass
            elif op == "!=":
                ok = not ok
            else:
                return None
        elif op == "==":
            ok = lhs == rhs
        elif op == "!=":
            ok = lhs != rhs
        elif op == ">=":
            ok = lhs >= rhs
        elif op == "<=":
            ok = lhs <= rhs
        elif op == ">":
            ok = lhs > rhs
        elif op == "<":
            ok = lhs < rhs
        else:
            if len(want) < 2:
                return None
            ok = lhs >= rhs and got[: len(want) - 1] == want[: len(want) - 1]
        if not ok:
            return False
    return True


def _marker_is_active(marker: str) -> "bool | None":
    if not marker:
        return True
    for module_name in ("packaging.markers", "pip._vendor.packaging.markers"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        try:
            return bool(module.Marker(marker).evaluate())
        except Exception:
            return None
    return None


def _requirement_pins(req: "Path | None") -> "dict[str, list[str]]":
    pins: "dict[str, list[str]]" = {}
    if req is None:
        return pins
    try:
        text = req.read_text(encoding = "utf-8-sig")
    except OSError:
        return pins
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-") or "@" in line:
            continue
        line, _, marker = line.partition(";")
        if _marker_is_active(marker.strip()) is False:
            continue
        line = line.strip()
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$", line)
        if not match:
            continue
        pins.setdefault(_canonical_dist_name(match.group(1)), []).append(match.group(2).strip())
    return pins


# Skipped for deps: whisper needs tiktoken, so filtering tiktoken's own line is not enough.
WINDOWS_ARM64_SKIP_UNBLOCKED_BY = {
    "librosa": ("llvmlite", "numba", "soxr"),
    "openai_whisper": ("llvmlite", "numba", "tiktoken"),
}


# {blocker: (specifier, package stating it, that package's pinned version)}
WINDOWS_ARM64_BLOCKER_FLOORS: "dict[str, tuple[str, str, str]]" = {
    "numba": (">=0.51.0", "librosa", "0.11.0"),
    "soxr": (">=0.3.2", "librosa", "0.11.0"),
}


# Floors, since --no-deps takes anything hosted.
WINDOWS_ARM64_WHEELHOUSE_OPTIONALS = {
    "xformers": ">=0.0.22.post7",
    "sqlite-vec": "",
}


def _wheelhouse_hosts(name: str) -> bool:
    return bool(_find_links_wheel_versions().get(_canonical_dist_name(name)))


def _wheelhouse_best_version(name: str, floor: str) -> "str | None":
    hosted = _find_links_wheel_versions().get(_canonical_dist_name(name)) or ()
    usable = [
        version
        for version in hosted
        if not floor or _version_satisfies(version, floor) is not False
    ]
    if not usable:
        return None
    try:
        from packaging.version import Version
        return max(usable, key = Version)
    except Exception:
        return sorted(usable)[-1]


def _wheelhouse_torchcodec_version(torch_version: "str | None") -> "str | None":
    if not _is_win_arm64_interpreter() or not torch_version:
        return None
    spec = _select_torchcodec_spec(torch_version)
    if spec is None:
        return None
    return _wheelhouse_best_version("torchcodec", spec.split("torchcodec", 1)[1])


def _install_sqlite_vec_for_x64_python() -> None:
    """An x64 Python on Windows ARM64 reports the machine, so the requirement skips a wheel that fits it."""
    if not IS_WINDOWS or _installed_distribution_version("sqlite-vec") is not None:
        return
    text = (REQ_ROOT / "studio.txt").read_text(encoding = "utf-8")
    pin = re.search(r"^sqlite-vec==[^\s;]+", text, re.MULTILINE)
    if pin and not pip_install_try(f"Installing {pin[0]}", "--no-deps", pin[0], constrain = False):
        _note("could not install sqlite-vec; searching documents stays off")


def _install_wheelhouse_optionals() -> None:
    """--no-deps stops xformers pulling torch off its CUDA build."""
    if not _is_win_arm64_interpreter():
        _install_sqlite_vec_for_x64_python()
        return
    for name, floor in WINDOWS_ARM64_WHEELHOUSE_OPTIONALS.items():
        version = _wheelhouse_best_version(name, floor)
        if version is None:
            if _wheelhouse_hosts(name):
                _note(f"windows on arm: the wheelhouse {name} is below {floor}; leaving it off")
            if _canonical_dist_name(name) == "xformers":
                _evict_xformers_built_for_another_torch()
            continue
        installed = pip_install_try(
            f"Installing {name}=={version} from the Windows on ARM wheelhouse",
            "--no-deps",
            "--no-cache-dir",
            f"{name}=={version}",
            constrain = False,
        )
        if not installed:
            _note(f"windows on arm: could not install the wheelhouse {name}; feature stays off")
        # Check even if refresh failed: an earlier torch's copy is still resident.
        if _canonical_dist_name(name) == "xformers" and _evict_xformers_built_for_another_torch():
            continue
        if not installed:
            continue
        _note(f"windows on arm: installed {name}=={version} from the wheelhouse")


def _torch_build_family(label: str) -> str:
    tag = label.partition("+")[2].strip().lower()
    if tag.startswith("cu"):
        major = _cuda_major_from_torch_version(label)
        return f"cuda{major}" if major else ""
    for prefix in ("rocm", "xpu", "cpu"):
        if tag.startswith(prefix):
            return prefix
    return ""


def _evict_xformers_built_for_another_torch(
    scope: str = "windows on arm", family_only: bool = False
) -> bool:
    """family_only keeps a same-CUDA-major build (stable ABI since xFormers 0.0.34)."""
    built_for = _resident_xformers_build_torch()
    resident = str(_probe_installed_torch_version() or "")
    if not (built_for and resident and built_for != resident):
        return False
    if family_only:
        built_family, resident_family = (
            _torch_build_family(built_for),
            _torch_build_family(resident),
        )
        if not (built_family and resident_family and built_family != resident_family):
            return False
    if not _uninstall_distribution("xformers"):
        _safe_print(
            f"   [WARN] {scope}: xFormers was built for torch {built_for}, not {resident}, "
            "and could not be removed; its compiled operations stay unavailable."
        )
        return False
    _note(
        f"{scope}: xFormers was built for torch "
        f"{built_for}, not {resident} -- removed; attention uses torch SDPA"
    )
    return True


def _evict_xformers_requiring_another_torch() -> bool:
    """--overrides can leave torch requirements unmet even if torch is unchanged (#11545)."""
    mismatch = xformers_torch_requirement_unmet()
    if mismatch is None:
        return False
    xformers_version, requirement, torch_version = mismatch
    if not _uninstall_distribution("xformers"):
        _safe_print(
            f"   [WARN] xformers {xformers_version} requires torch{requirement}, not "
            f"{torch_version}, and could not be removed; diffusers cannot import it."
        )
        return False
    _note(
        f"xformers {xformers_version} requires torch{requirement}, not {torch_version} "
        "-- removed; attention uses torch SDPA"
    )
    return True


_MSLK_LOAD_CHECK = (
    "import glob, os, sys, mslk, torch; "
    "libs = glob.glob(os.path.join(os.path.dirname(mslk.__file__), '*.so')); "
    # torch records resolved paths; the venv or uv's links may be symlinks.
    "sys.exit(not any(os.path.realpath(p) in torch.ops.loaded_libraries for p in libs))"
)


def _mslk_importable() -> bool:
    importlib.invalidate_caches()
    if importlib.util.find_spec("mslk") is None:
        return False
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _MSLK_LOAD_CHECK],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = _FLASH_ATTN_IMPORT_PROBE_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _mslk_matches(mslk_url: "str | None") -> bool:
    if not mslk_url or importlib.util.find_spec("mslk") is None:
        return False
    wanted = urllib.parse.unquote(mslk_url.rsplit("/mslk-", 1)[-1]).split("-", 1)[0]
    return _installed_distribution_version("mslk") == wanted


def _ensure_xformers_mslk() -> None:
    """PyPI can leave Linux CUDA xFormers 0.0.36+ with no usable mslk (#24761)."""
    # install.ps1 pins xFormers on Windows.
    if NO_TORCH or IS_WINDOWS or IS_MACOS or not xformers_requires_mslk():
        return
    _ran, importable, torch_version, _hip, cuda = _probe_torch_runtime()
    if not importable or not cuda:
        return
    env = {
        "python_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
        "torch_version": torch_version or "",
        "cuda_version": cuda,
        "platform_tag": wheel_platform_tag() or "",
    }
    mslk_url = mslk_wheel_url(env)
    importlib.invalidate_caches()
    if _mslk_matches(mslk_url) or _mslk_importable() or package_installs_offline_env():
        return

    def _install(label: str, url: str, verify, reinstall: bool) -> str:
        _count_install_action()
        with _install_heartbeat(label):
            return install_prebuilt(
                url,
                install = install_wheel,
                verify = verify,
                on_failed = lambda installer, result: _print_optional_install_failure(
                    f"Installing {label} wheel with {installer}", result
                ),
                use_uv = USE_UV,
                uv_needs_system = UV_NEEDS_SYSTEM,
                reinstall = reinstall,
            )

    # Only a 404 proves nothing is published: mirrors may refuse HEAD yet serve the wheel.
    if mslk_url and url_exists(mslk_url) is not False:
        outcome = _install(
            "mslk",
            mslk_url,
            _mslk_importable,
            _installed_distribution_version("mslk") is not None,
        )
        if outcome == "installed":
            _note("installed mslk for xFormers")
            return
        if outcome == "rejected":
            # torchao imports resident mslk unguarded: one that cannot load must not stay.
            _uninstall_distribution("mslk")
    xformers_url = xformers_wheel_url(env)
    if xformers_url and url_exists(xformers_url) is not False:
        if (
            _install("xFormers", xformers_url, lambda: not xformers_requires_mslk(), True)
            == "installed"
        ):
            _note("installed an xFormers that does not need mslk")
            if importlib.util.find_spec("mslk") is not None:
                _uninstall_distribution("mslk")


WINDOWS_ARM64_PUBLIC_INDEX_WHEELS: "dict[str, dict[str, str]]" = {
    "llvmlite": {"cp314": "0.49.0"},
    "numba": {"cp314": "0.67.0"},
}


def _uv_config_files() -> "list[tuple[Path, str]]":
    """UV_NO_CONFIG discovers nothing; else UV_CONFIG_FILE, or project, the user file, system."""
    if _uv_env_flag("UV_NO_CONFIG"):
        return []
    explicit = os.environ.get("UV_CONFIG_FILE", "").strip()
    if explicit:
        return [(Path(explicit), "")]
    found: "list[tuple[Path, str]]" = []
    here = Path.cwd()
    for d in (here, *here.parents):
        uv_toml = d / "uv.toml"
        if uv_toml.is_file():
            found.append((uv_toml, ""))
            break
        pyproject = d / "pyproject.toml"
        if pyproject.is_file():
            try:
                text = pyproject.read_text(encoding = "utf-8")
            except OSError:
                text = ""
            if re.search(r"(?m)^\s*\[+tool\.uv(\.|\])", text):
                found.append((pyproject, "tool.uv"))
                break
    if IS_WINDOWS:
        user = os.environ.get("APPDATA", "")
        system = os.environ.get("PROGRAMDATA", "")
        if user:
            found.append((Path(user) / "uv" / "uv.toml", ""))
        if system:
            found.append((Path(system) / "uv" / "uv.toml", ""))
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "") or str(Path.home() / ".config")
        found.append((Path(xdg) / "uv" / "uv.toml", ""))
        found.append((Path("/etc/uv/uv.toml"), ""))
    return [(p, table) for p, table in found if p.is_file()]


def _uv_config_index_policy() -> "dict[str, object]":
    """{no_index, default_index, unreadable} from uv's discovered configuration.

    Project outranks user outranks system for a scalar, so the first file that sets a key
    decides it. Only the keys that decide where a resolve looks are read: no-index and
    default-index (index-url is the older spelling), at the top level and under [pip], and
    an [[index]] entry carrying default = true. A file this cannot parse is reported rather
    than guessed at.
    """
    policy: "dict[str, object]" = {
        "no_index": None,
        "default_index": None,
        "unreadable": False,
        "extra_indexes": [],
    }
    try:
        import tomllib
    except ImportError:
        policy["unreadable"] = bool(_uv_config_files())
        return policy
    for path, table in _uv_config_files():
        try:
            with open(path, "rb") as fh:
                data = tomllib.load(fh)
        except (OSError, ValueError):
            policy["unreadable"] = True
            continue
        section = data
        for part in [p for p in table.split(".") if p]:
            section = section.get(part, {}) if isinstance(section, dict) else {}
        if not isinstance(section, dict):
            continue
        # uv pip (0.10.7): [pip] scalars beat top-level; [[index]] default = true beats both.
        pip_scope = section.get("pip", {}) if isinstance(section.get("pip"), dict) else {}
        file_no_index = None
        for scope in (pip_scope, section):
            if file_no_index is None and isinstance(scope.get("no-index"), bool):
                file_no_index = scope["no-index"]
        file_default = None
        extras: list[str] = []
        indexes = section.get("index")
        if isinstance(indexes, list):
            for entry in indexes:
                if not isinstance(entry, dict) or not isinstance(entry.get("url"), str):
                    continue
                if entry.get("explicit") is True:
                    # uv: explicit with default = true also drops PyPI as default; not modelled.
                    if entry.get("default") is True:
                        policy["unreadable"] = True
                    continue
                if entry.get("default") is True:
                    if file_default is None:
                        file_default = entry["url"]
                else:
                    extras.append(entry["url"])
        for scope in (pip_scope, section):
            value = scope.get("extra-index-url")
            if isinstance(value, str):
                extras.append(value)
            elif isinstance(value, list):
                extras.extend(v for v in value if isinstance(v, str))
        policy["extra_indexes"] = list(policy["extra_indexes"]) + extras
        if file_default is None:
            for scope in (pip_scope, section):
                for key in ("default-index", "index-url"):
                    if file_default is None and isinstance(scope.get(key), str):
                        file_default = scope[key]
        if policy["no_index"] is None and file_no_index is not None:
            policy["no_index"] = file_no_index
        if policy["default_index"] is None and file_default is not None:
            policy["default_index"] = file_default
    return policy


def _url_is_public_pypi(url: str) -> bool:
    """Compare the host: "https://pypi.org.corp.example/simple" is not public PyPI."""
    try:
        from urllib.parse import urlsplit
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return False
    # The installers' own fallback mirror is a full copy of PyPI.
    return (host is not None and host.lower() == "pypi.org") or url.strip().rstrip("/") == (
        "https://tuna.mirrors.cernet.edu.cn/pypi/web/simple"
    )


def _public_pypi_is_reachable() -> bool:
    """Doubt is False: packages stay skipped."""
    if USE_UV:
        return _uv_reaches_public_pypi()
    return _pip_reaches_public_pypi()


def _uv_env_flag(name: str) -> bool:
    """Stripping matches setup.sh and the PowerShell Test-UvEnvFlag copies."""
    return os.environ.get(name, "").strip().lower() in ("1", "t", "true", "y", "yes", "on")


def _pip_env_flag(name: str) -> bool:
    """A non-empty, non-boolean value exits pip with "is not a valid value"."""
    return os.environ.get(name, "").strip().lower() in ("1", "t", "true", "y", "yes", "on")


def _no_index_requested() -> bool:
    """Our convention: for UV_NO_INDEX uv defines no such environment variable, only the --no-index flag."""
    return _uv_env_flag("UV_NO_INDEX")


def _uv_reaches_public_pypi() -> bool:
    if _uv_is_offline() or _no_index_requested():
        return False
    extra_is_pypi = any(
        _url_is_public_pypi(u)
        for var in ("UV_INDEX", "UV_EXTRA_INDEX_URL")
        for u in os.environ.get(var, "").split()
    )
    for var in ("UV_DEFAULT_INDEX", "UV_INDEX_URL"):
        value = os.environ.get(var, "").strip()
        if value:
            return extra_is_pypi or _url_is_public_pypi(value)
    policy = _uv_config_index_policy()
    if policy["unreadable"] or policy["no_index"] is True:
        return False
    extra_is_pypi = extra_is_pypi or any(
        _url_is_public_pypi(u) for u in policy["extra_indexes"] if isinstance(u, str)
    )
    default = policy["default_index"]
    if isinstance(default, str) and not _url_is_public_pypi(default):
        return extra_is_pypi
    return True


def _pip_reaches_public_pypi() -> bool:
    if _pip_env_flag("PIP_NO_INDEX"):
        return False
    extra_is_pypi = any(
        _url_is_public_pypi(u) for u in os.environ.get("PIP_EXTRA_INDEX_URL", "").split()
    )
    value = os.environ.get("PIP_INDEX_URL", "").strip()
    if value:
        return extra_is_pypi or _url_is_public_pypi(value)
    policy = _pip_config_index_policy()
    if policy["unreadable"] or policy["no_index"] is True:
        return False
    extra_is_pypi = extra_is_pypi or any(_url_is_public_pypi(u) for u in policy["extra_index_urls"])
    index_url = policy["index_url"]
    if isinstance(index_url, str) and not _url_is_public_pypi(index_url):
        return extra_is_pypi
    return True


def _pip_config_index_policy() -> "dict[str, object]":
    policy: "dict[str, object]" = {
        "no_index": None,
        "index_url": None,
        "extra_index_urls": [],
        "unreadable": False,
    }
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pip", "config", "list"],
            capture_output = True,
            text = True,
            timeout = 60,
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        policy["unreadable"] = True
        return policy
    if done.returncode != 0:
        policy["unreadable"] = True
        return policy
    found: "dict[str, dict[str, str]]" = {"global": {}, "install": {}}
    for line in done.stdout.splitlines():
        m = re.match(r"^(global|install)\.([a-z-]+)=(.*)$", line.strip())
        if not m:
            continue
        section, key, raw = m.groups()
        raw = raw.strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1]
        found[section][key] = raw
    for section in ("global", "install"):
        keys = found[section]
        if "no-index" in keys:
            policy["no_index"] = keys["no-index"].strip().lower() in ("1", "true", "yes", "on")
        if keys.get("index-url", "").strip():
            policy["index_url"] = keys["index-url"].strip()
        if "extra-index-url" in keys:
            # pip prints the repr: a multi-line value arrives with a literal backslash-n.
            policy["extra_index_urls"] = [
                u for u in re.split(r"\s+|\\n", keys["extra-index-url"]) if u
            ]
    return policy


def _woa_pypi_provided_versions() -> "dict[str, set[str]]":
    provided: "dict[str, set[str]]" = {}
    for entry in os.environ.get("UNSLOTH_WOA_PYPI_PROVIDED", "").split():
        name, sep, version = entry.partition("==")
        if sep and name and version:
            provided.setdefault(_canonical_dist_name(name), set()).add(version)
    return provided


def _public_index_win_arm64_versions(canonical: str) -> "set[str]":
    if not _is_win_arm64_interpreter() or not _public_pypi_is_reachable():
        return set()
    return {
        version
        for tag, version in WINDOWS_ARM64_PUBLIC_INDEX_WHEELS.get(canonical, {}).items()
        if _wheel_matches_interpreter(f"{canonical}-{version}-{tag}-{tag}-win_arm64.whl")
    } | _woa_pypi_provided_versions().get(_canonical_dist_name(canonical), set())


def _windows_arm64_skip_packages(req: "Path | None" = None) -> set[str]:
    available = _find_links_wheel_versions()
    if not available and not any(
        _public_index_win_arm64_versions(name)
        for name in set(WINDOWS_ARM64_PUBLIC_INDEX_WHEELS) | set(_woa_pypi_provided_versions())
    ):
        return set(WINDOWS_ARM64_SKIP_PACKAGES)
    pins = _requirement_pins(req)

    def hosted(name: str) -> bool:
        canonical = _canonical_dist_name(name)
        versions = set(available.get(canonical) or ()) | _public_index_win_arm64_versions(canonical)
        if not versions:
            return False
        clauses = [clause for clause in pins.get(canonical, []) if clause]
        if not clauses:
            floor = WINDOWS_ARM64_BLOCKER_FLOORS.get(canonical)
            if floor is None:
                return True
            clauses = [floor[0]]
        verdicts = [_version_satisfies(v, c) for v in versions for c in clauses]
        if any(verdict is True for verdict in verdicts):
            return True
        return any(verdict is None for verdict in verdicts)

    keep_skipping: set[str] = set()
    for package in WINDOWS_ARM64_SKIP_PACKAGES:
        canonical = _canonical_dist_name(package)
        blockers = WINDOWS_ARM64_SKIP_UNBLOCKED_BY.get(canonical)
        if blockers:
            if all(hosted(b) for b in blockers):
                continue
        elif hosted(package):
            continue
        keep_skipping.add(package)
    return keep_skipping


# Lowercase, matched as prefixes of the requirement lines.
# librosa is skipped without torch: its numba chain fails (#5046).
NO_TORCH_SKIP_PACKAGES = {
    "torchaudio",
    "timm",
    "torchcodec",
    "openai-whisper",
    "librosa",
    "descript-audio",
    "snac",
    "julius",
    "pyloudnorm",
    "argbind",
    "randomname",
    "einx",
    "uroman",
    "mecab",
    "spandrel",
    "tensorboard",
    "soxr",
    "msgpack",
    "ftfy",
    "openai",
}
# MLX imports these on a Mac. Data Recipes install tiktoken themselves.
if not IS_MACOS:
    NO_TORCH_SKIP_PACKAGES |= {"sentencepiece", "protobuf", "tiktoken"}

# No PyPI wheel at any version, except claude-agent-sdk, whose wheels bundle a ~150 MB CLI Studio never runs.
# Keep in sync with .github/scripts/clean-machine-assert.sh and .github/scripts/assert-nobuild.ps1.
SDIST_ONLY_PACKAGES = (
    "openai-whisper",
    "argbind",
    "randomname",
    "antlr4-python3-runtime",
    "claude-agent-sdk",
)


def _sdist_only_build_args(*names: str) -> list[str]:
    args: list[str] = []
    for name in names:
        args += ["--no-binary", name]
    return args


def _extras_sdist_only_packages() -> tuple[str, ...]:
    names = list(SDIST_ONLY_PACKAGES)
    # MeCab==0.996.5 (macOS cp314+) is the last release with an sdist.
    if IS_MACOS and sys.version_info >= (3, 14):
        names.append("MeCab")
    return tuple(names)


def _select_flash_attn_version(torch_mm: str) -> str | None:
    return flash_attn_package_version(torch_mm)


def _build_flash_attn_wheel_url(env: dict[str, str]) -> str | None:
    return flash_attn_wheel_url(env)


def _print_optional_install_failure(label: str, result: subprocess.CompletedProcess[str]) -> None:
    _step("warning", f"{label} failed (exit code {result.returncode})", _warn)
    if result.stdout:
        _safe_print(_redact_install_output(result.stdout).strip())


def _flash_attn_install_disabled() -> bool:
    return os.getenv("UNSLOTH_STUDIO_SKIP_FLASHATTN_INSTALL") == "1"


_FLASH_ATTN_IMPORT_PROBE_TIMEOUT = 300


def _flash_attn_importable() -> bool:
    """Bounded child: a wrong-arch wheel installs with exit 0 yet fails or hangs on import."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", _rocm_flash_attn.IMPORT_PROBE],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = _FLASH_ATTN_IMPORT_PROBE_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _remove_rejected_flash_attn() -> bool:
    return _uninstall_distribution("flash-attn")


def _remove_stale_flash_attn() -> None:
    if _remove_rejected_flash_attn():
        _step(
            "warning",
            "flash-attn was built for another torch or CUDA and does not import; removed it",
            _warn,
        )
    else:
        _step(
            "warning",
            "flash-attn was built for another torch or CUDA and could not be removed; "
            "uninstall flash-attn manually",
            _warn,
        )


def _int8_gemm_install_disabled() -> bool:
    if os.getenv("UNSLOTH_STUDIO_SKIP_I8GEMM_INSTALL") == "1":
        return True
    return (os.getenv("UNSLOTH_DIFFUSION_INT8_CUTLASS") or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


_WHEEL_LOOK_AGAIN_SECONDS = 5


def _wheel_is_published(wheel_url: str, look_again: bool = True) -> "bool | None":
    """None: still no answer, so the caller tries the download itself."""
    logger = logging.getLogger("backend.utils.wheel_utils")
    was_disabled, logger.disabled = logger.disabled, not VERBOSE
    try:
        found = url_exists(wheel_url)
        if found is None and look_again and not _uv_is_offline():
            time.sleep(_WHEEL_LOOK_AGAIN_SECONDS)
            found = url_exists(wheel_url)
        return found
    finally:
        logger.disabled = was_disabled


def _download_retries(answered: "bool | None"):
    """After no answer, retries behind a firewall that drops GitHub cost minutes per wheel."""
    names = () if answered else ("UV_HTTP_RETRIES", "PIP_RETRIES")
    return _temporary_environ({name: "0" for name in names if name not in os.environ})


def _install_optional_wheel(
    wheel_url: str, distribution: str, version: str, *, name: str, without: str, updating: bool
) -> None:
    found = _wheel_is_published(wheel_url, look_again = not updating)
    if found is False:
        return
    outcome = "failed"
    retry = "`unsloth studio update` tries again."
    # An update takes one short look; only the full pass downloads without an answer.
    if found or not updating:
        if updating:
            retry = f"{_FULL_DEPS_ENV}=1 tries again."

        def _on_failed(installer: str, result: "subprocess.CompletedProcess[str]") -> None:
            if found or VERBOSE:
                _print_optional_install_failure(f"Installing the {name} with {installer}", result)

        _count_install_action()
        with _install_heartbeat(name), _download_retries(found):
            outcome = install_prebuilt(
                wheel_url,
                install = install_wheel,
                verify = lambda: _installed_distribution_version(distribution) == version,
                on_failed = _on_failed,
                use_uv = USE_UV,
                uv_needs_system = UV_NEEDS_SYSTEM,
                reinstall = _installed_distribution_version(distribution) is not None,
            )
    if outcome != "installed":
        _step("warning", f"Continuing without the {name}: {without}. {retry}", _warn)


def _int8_gemm_missing() -> bool:
    return not (
        _int8_gemm_install_disabled()
        or NO_TORCH
        or IS_MACOS
        or not int8_gemm_platform_supported()
        or _installed_distribution_version(I8GEMM_DISTRIBUTION) == I8GEMM_VERSION
    )


def _int8_gemm_url_on_disk() -> "str | None":
    """Read from version.py: importing torch would add seconds to every update."""
    return int8_gemm_wheel_url(
        {
            "platform_tag": wheel_platform_tag() or "",
            "cuda_major": _torch_version_py_value("cuda").split(".", 1)[0],
            "hip_version": _torch_version_py_value("hip"),
        }
    )


def _ensure_int8_gemm(updating: bool = False) -> None:
    if not _int8_gemm_missing():
        return
    if updating:
        wheel_url = _int8_gemm_url_on_disk()
    else:
        # Bounded: a wedged Windows driver must not hang setup.
        wheel_url = int8_gemm_wheel_url(
            probe_torch_wheel_env(
                timeout = _FLASH_ATTN_IMPORT_PROBE_TIMEOUT if IS_WINDOWS else None,
                include_windows = True,
            )
        )
    if wheel_url:
        _install_optional_wheel(
            wheel_url,
            I8GEMM_DISTRIBUTION,
            I8GEMM_VERSION,
            name = "prebuilt INT8 kernels",
            without = "INT8 images and video can be slower",
            updating = updating,
        )


def _triton_helper_missing() -> bool:
    return (
        IS_WINDOWS
        and not NO_TORCH
        and _installed_distribution_version("triton-windows") is not None
        and _installed_distribution_version(TRITON_HELPER_DISTRIBUTION) != TRITON_HELPER_VERSION
    )


def _ensure_triton_helper(updating: bool = False) -> None:
    if not _triton_helper_missing():
        return
    wheel_url = triton_helper_wheel_url()
    if wheel_url:
        _install_optional_wheel(
            wheel_url,
            TRITON_HELPER_DISTRIBUTION,
            TRITON_HELPER_VERSION,
            name = "signed Triton helper",
            without = "Triton compiles its own",
            updating = updating,
        )


def _add_missing_wheels() -> None:
    """Each is tried once per version: the wheel may not fit this PC."""
    global USE_UV
    if NO_TORCH or _uv_is_offline():
        return
    for label, name, key, version, missing, ensure in (
        (
            "int8",
            "prebuilt kernels",
            "int8_gemm_tried",
            I8GEMM_VERSION,
            lambda: _int8_gemm_missing() and _int8_gemm_url_on_disk() is not None,
            _ensure_int8_gemm,
        ),
        (
            "triton",
            "signed helper",
            "triton_helper_tried",
            TRITON_HELPER_VERSION,
            _triton_helper_missing,
            _ensure_triton_helper,
        ),
    ):
        if not missing():
            continue
        if (install_manifest.read_manifest() or {}).get(key) == version:
            _step(label, f"{name} not installed ({_FULL_DEPS_ENV}=1 tries again)", _dim)
            continue
        with install_manifest.pass_lock() as uncontended:
            if not uncontended:
                return
            USE_UV = _bootstrap_uv()
            before = _INSTALL_ACTIONS
            ensure(updating = True)
            if _INSTALL_ACTIONS > before:  # else the download was unreachable, not tried
                install_manifest.update_manifest(**{key: version})
        if not missing():
            _step(label, f"{name} installed")


def _flash_attn_gpu_below_floor() -> bool:
    """No visible GPU is False: image builds install first."""
    return gpu_below_flash_attn_floor()


def _replace_nvidia_woa_flash_attn(env: dict[str, str] | None) -> None:
    ours = _build_flash_attn_wheel_url(env) if env else None
    nvidia = nvidia_woa_flash_attn_wheel_url(env)
    if not ours or ours == nvidia or not url_exists(ours):
        return
    _count_install_action()
    with _install_heartbeat("flash-attn"):
        for wheel_url in (ours, nvidia):
            outcome = install_prebuilt(
                wheel_url,
                install = install_wheel,
                verify = _flash_attn_importable,
                on_failed = lambda installer, wheel_result: _print_optional_install_failure(
                    f"Replacing flash-attn with the smaller wheel with {installer}",
                    wheel_result,
                ),
                use_uv = USE_UV,
                uv_needs_system = UV_NEEDS_SYSTEM,
                reinstall = True,
            )
            if outcome == "installed":
                return
            # A failed download keeps the working copy; only a rejected wheel replaced it.
            if outcome == "failed" and _flash_attn_importable():
                return
            if not nvidia:
                break
    _remove_stale_flash_attn()


def _ensure_flash_attn() -> None:
    if _flash_attn_install_disabled():
        return
    if NO_TORCH:
        return
    if IS_MACOS:
        return
    works = _flash_attn_importable()
    if works and not is_nvidia_woa_flash_attn(_installed_distribution_version("flash-attn")):
        return

    env = probe_torch_wheel_env(
        timeout = _FLASH_ATTN_IMPORT_PROBE_TIMEOUT if IS_WINDOWS else None,
        include_windows = True,
    )
    # a failed flash-attn probe proves staleness only if torch still imports.
    stale = env is not None and _installed_distribution_version("flash-attn") is not None
    if works:
        _replace_nvidia_woa_flash_attn(env)
        return
    if env is not None and env.get("hip_version") and not IS_WINDOWS:
        _ensure_rocm_triton_flash_attn(env, stale)
        return
    wheel_url = _build_flash_attn_wheel_url(env) if env else None
    if wheel_url and not (env or {}).get("hip_version") and _flash_attn_gpu_below_floor():
        _note("flash-attn needs an sm80 or newer GPU; skipped")
        if stale:
            _remove_stale_flash_attn()
        return
    wheel_available = _wheel_is_published(wheel_url) if wheel_url else False
    if wheel_available is not False:

        def _on_failed(installer: str, result: "subprocess.CompletedProcess[str]") -> None:
            if wheel_available or VERBOSE:
                _print_optional_install_failure(
                    f"Installing flash-attn prebuilt wheel with {installer}", result
                )

        _count_install_action()
        with _install_heartbeat("flash-attn"), _download_retries(wheel_available):
            outcome = install_prebuilt(
                wheel_url,
                install = install_wheel,
                verify = _flash_attn_importable,
                on_failed = _on_failed,
                use_uv = USE_UV,
                uv_needs_system = UV_NEEDS_SYSTEM,
                reinstall = stale,
            )
        if outcome == "installed":
            return
        if outcome == "rejected":
            # metadata detection imports rejected wheels in the training process.
            if _remove_rejected_flash_attn():
                _step(
                    "warning",
                    "flash-attn wheel installed but is not importable on this GPU; removed it",
                    _warn,
                )
            else:
                _step(
                    "warning",
                    "flash-attn wheel is not importable on this GPU and could not be "
                    "removed; uninstall flash-attn manually before training",
                    _warn,
                )
        elif stale:
            _remove_stale_flash_attn()
        _step(
            "warning",
            "Continuing without flash-attn"
            if wheel_available or outcome == "rejected"
            else "The flash-attn prebuilt wheel could not be downloaded; continuing without it. "
            f"{_FULL_DEPS_ENV}=1 tries again.",
            _warn,
        )
        return

    if wheel_url is None:
        if IS_WINDOWS:
            _note("no flash-attn prebuilt wheel for this torch build; skipped")
        else:
            _step("warning", "No compatible flash-attn prebuilt wheel found", _warn)
    else:
        _step("warning", "No published flash-attn prebuilt wheel found", _warn)
    if stale:
        _remove_stale_flash_attn()


def _rocm_gfx_codes() -> list[str]:
    try:
        return _detect_amd_gfx_codes()
    except Exception:
        return []


@contextlib.contextmanager
def _temporary_environ(values: dict[str, str]):
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _ensure_rocm_triton_flash_attn(env: dict[str, str], stale: bool) -> None:
    reason = _rocm_flash_attn.install_skip_reason(
        platform = sys.platform,
        hip_version = env.get("hip_version"),
        gfx_codes = _rocm_gfx_codes(),
    )
    if reason is not None:
        _note(f"flash-attn (ROCm Triton backend) skipped: {reason}")
        if stale:
            _remove_stale_flash_attn()
        return
    with _install_heartbeat("flash-attn"):
        deps_ok = pip_install_try(
            "Installing flash-attn build dependencies",
            "--no-cache-dir",
            *_rocm_flash_attn.FLASH_ATTN_TRITON_AMD_BUILD_DEPS,
        )
        installed = False
        if deps_ok:
            with _temporary_environ(_rocm_flash_attn.FLASH_ATTN_TRITON_AMD_BUILD_ENV):
                installed = pip_install_try(
                    "Installing flash-attn (ROCm Triton backend)",
                    "--no-build-isolation",
                    "--no-deps",
                    "--no-cache-dir",
                    *(["--force-reinstall"] if stale else []),
                    _rocm_flash_attn.FLASH_ATTN_TRITON_AMD_SPEC,
                    constrain = False,
                )
    if installed and _flash_attn_importable():
        _note("flash-attn installed (ROCm Triton backend)")
        return
    if _installed_distribution_version("flash-attn") is not None:
        _remove_stale_flash_attn()
    _step("warning", "Continuing without flash-attn (ROCm Triton backend did not install)", _warn)


# Keep in step with kernel_install.KERNELS' import check.
_SSM_KERNEL_EXTENSIONS = {"causal_conv1d": "causal_conv1d_cuda", "mamba_ssm": "selective_scan_cuda"}
_SSM_EXTENSION_BROKEN_EXIT = 87
# No selective_scan_cuda means the extension-free mamba_ssm wheel (Triton route).
_SSM_EXTENSION_OPTIONAL = {"selective_scan_cuda"}
_SSM_EXTENSION_PROBE = (
    "import importlib.util\n"
    "import sys\n"
    "import torch\n"
    "if {optional} and importlib.util.find_spec('{extension}') is None:\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    import {extension}\n"
    "except (ImportError, OSError) as exc:\n"
    "    print('{extension}: %s: %s' % (type(exc).__name__, exc), file = sys.stderr)\n"
    "    sys.exit({code})\n"
)


def _ssm_extension_probe(extension: str) -> str:
    return _SSM_EXTENSION_PROBE.format(
        extension = extension,
        code = _SSM_EXTENSION_BROKEN_EXIT,
        optional = extension in _SSM_EXTENSION_OPTIONAL,
    )


def _probe_tail(stderr) -> str:
    lines = [line for line in str(stderr or "").strip().splitlines() if line.strip()]
    return " | ".join(lines[-3:])[-400:]


def _run_import_probe(code: str):
    try:
        return subprocess.run(
            [sys.executable, "-c", code],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.PIPE,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _FLASH_ATTN_IMPORT_PROBE_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _remove_stale_ssm_kernels() -> None:
    """Remove only on proof the extension fails: offline machines could not reinstall."""
    if NO_TORCH or IS_MACOS:
        return
    installed = [
        name
        for name in _SSM_KERNEL_EXTENSIONS
        if _installed_distribution_version(KERNELS[name][0]) is not None
    ]
    if not installed:
        return
    torch_probe = _run_import_probe("import torch")
    if torch_probe is None or torch_probe.returncode != 0:
        detail = "" if torch_probe is None else f": {_probe_tail(torch_probe.stderr)}"
        _note(f"torch did not import cleanly; kept {', '.join(installed)}{detail}")
        return
    for name in installed:
        distribution = KERNELS[name][0]
        extension = _SSM_KERNEL_EXTENSIONS[name]
        probe = _run_import_probe(_ssm_extension_probe(extension))
        if probe is None or probe.returncode == 0:
            continue
        tail = _probe_tail(probe.stderr)
        if probe.returncode != _SSM_EXTENSION_BROKEN_EXIT or extension not in tail:
            _note(f"could not check {name} (exit {probe.returncode}); kept it: {tail}")
            continue
        # Recheck: a worker may have reinstalled it as we waited.
        with kernel_install_lock(name) as held:
            if not held:
                _note(
                    f"{name} does not load with this torch, but its install lock is busy; kept it"
                )
                continue
            recheck = _run_import_probe(_ssm_extension_probe(extension))
            if recheck is not None and recheck.returncode == 0:
                _note(f"{name} now loads with this torch; kept it")
                continue
            recheck_tail = "" if recheck is None else _probe_tail(recheck.stderr)
            if (
                recheck is None
                or recheck.returncode != _SSM_EXTENSION_BROKEN_EXIT
                or extension not in recheck_tail
            ):
                code = "hung" if recheck is None else f"exit {recheck.returncode}"
                _note(f"could not re-check {name} ({code}); kept it: {recheck_tail}")
                continue
            tail = recheck_tail
            _count_install_action()
            try:
                removed = _uninstall_distribution(distribution)
            except OSError:
                removed = False
        why = (
            "is blocked by Windows Smart App Control"
            if code_integrity_block_reason(tail)
            else "does not load with this torch"
        )
        if removed:
            _step("warning", f"{name} {why}; removed it ({tail})", _warn)
        else:
            _step(
                "warning",
                f"{name} {why} and could not be removed; "
                f"uninstall {distribution} manually ({tail})",
                _warn,
            )


USE_UV = False
UV_NEEDS_SYSTEM = False


def _bootstrap_uv() -> bool:
    global UV_NEEDS_SYSTEM
    if not shutil.which("uv"):
        return False
    # Explicit --python: uv can ignore the activated venv on some platforms.
    probe = subprocess.run(
        ["uv", "pip", "freeze", "--python", sys.executable],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
        **_windows_hidden_subprocess_kwargs(),
    )
    if probe.returncode != 0:
        probe_sys = subprocess.run(
            ["uv", "pip", "freeze", "--system"],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            **_windows_hidden_subprocess_kwargs(),
        )
        if probe_sys.returncode != 0:
            return False
        UV_NEEDS_SYSTEM = True
    return True


# certifi 2026.10.19 drops emSign G3; pip <26.2.2 uses vendored certifi.
_TRUST_FLOOR_CERTIFI = "certifi>=2026.10.19"
_TRUST_FLOOR_PIP = "pip>=26.2.2"


def _trust_floor_specs() -> list[str]:
    wanted = [_TRUST_FLOOR_CERTIFI]
    if sys.version_info >= (3, 10):
        wanted.append(_TRUST_FLOOR_PIP)
    missing = []
    for spec in wanted:
        name, specifier = re.match(r"([a-z]+)(.*)", spec).groups()
        installed = _installed_distribution_version(name)
        if installed is None or _version_satisfies(installed, specifier) is not True:
            missing.append(spec)
    return missing


def _ensure_trust_floor() -> None:
    missing = _trust_floor_specs()
    if not missing:
        return
    if not pip_install_try("Raising the CA trust floor (" + ", ".join(missing) + ")", *missing):
        _note("warning: could not install " + ", ".join(missing) + "; retrying on the next update")


# Nothing else raises these in old installs; the last three fix denial of service.
_SECURITY_FLOORS = (
    "pillow>=13.0.0",  # GHSA-5x8w-8jj5-q52h, GHSA-8g5g-8vmr-9782
    "brotli>=1.2.1",  # GHSA-9v8h-qqgm-4m35
    "aiohttp>=3.14.4",
    "starlette>=1.3.1",
    "python-multipart>=0.0.30",
)


def _security_floor_specs() -> list[str]:
    # Outside a venv, Python may already have Pillow loaded: leave it.
    if sys.version_info < (3, 10) or sys.prefix == sys.base_prefix:
        return []
    importlib.invalidate_caches()
    below = []
    for spec in _SECURITY_FLOORS:
        name, floor = spec.split(">=")
        if name == "pillow" and sys.version_info < (3, 11):
            continue
        installed = _installed_distribution_version(name)
        if installed and _version_satisfies(installed, f">={floor}") is False:
            below.append(spec)
    return below


def _ensure_security_floors() -> None:
    for spec in _security_floor_specs():
        if not pip_install_try(f"Raising {spec} (security)", spec):
            _note(f"warning: could not install {spec}; retrying on the next update")


def _retry_security_floors() -> None:
    global USE_UV
    if _uv_is_offline() or not _security_floor_specs():
        return
    with install_manifest.pass_lock() as uncontended:
        if uncontended:
            USE_UV = _bootstrap_uv()
            _ensure_security_floors()


def _venv_pip_is_usable() -> bool:
    try:
        if importlib.util.find_spec("pip") is None:
            return False
    except (ImportError, ValueError):
        return False
    installed = _installed_distribution_version("pip")
    if not installed:
        return False
    try:
        major = int(re.match(r"\d+", installed).group(0))
    except (AttributeError, ValueError):
        return False
    if major < 23:
        return False
    if (
        sys.version_info >= (3, 10)
        and _version_satisfies(installed, _TRUST_FLOOR_PIP[3:]) is not True
    ):
        return False
    # Metadata survives a truncated pip, so one bounded python -m pip --version launch settles it.
    try:
        probe = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output = True,
            timeout = 60,
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _filter_requirements(req: Path, skip: set[str]) -> Path:
    lines = req.read_text(encoding = "utf-8").splitlines(keepends = True)
    filtered = [
        line for line in lines if not any(line.strip().lower().startswith(pkg) for pkg in skip)
    ]
    # Beside the source so relative -r/-c resolve.
    kwargs = dict(
        mode = "w",
        prefix = f".{req.stem}-filtered-",
        suffix = ".txt",
        delete = False,
        encoding = "utf-8",
    )
    try:
        tmp = tempfile.NamedTemporaryFile(dir = req.parent, **kwargs)
    except OSError:
        tmp = tempfile.NamedTemporaryFile(**kwargs)
    tmp.writelines(filtered)
    tmp.close()
    return Path(tmp.name)


_DATASETS_VIDEOREADER_SAFE_SPEC = install_manifest.DATASETS_VIDEOREADER_SAFE_SPEC


def _torchvision_lacks_videoreader(version: "str | None" = None) -> bool:
    if version is None:
        version = _installed_distribution_version("torchvision")
    return install_manifest.torchvision_lacks_videoreader(version)


def _datasets_pin_for_torchvision(
    req: Path, torchvision_version: "str | None" = None
) -> "Path | None":
    if not _torchvision_lacks_videoreader(torchvision_version):
        return None
    lines = req.read_text(encoding = "utf-8").splitlines(keepends = True)
    out: list[str] = []
    changed = False
    for line in lines:
        _name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if _name and re.sub(r"[-_.]+", "-", _name.group(1)).lower() == "datasets":
            _marker = line.split("#", 1)[0].partition(";")[2].strip()
            line = _DATASETS_VIDEOREADER_SAFE_SPEC + (f"; {_marker}" if _marker else "") + "\n"
            changed = True
        out.append(line)
    return _write_filtered(req, out) if changed else None


def _write_filtered(req: Path, lines: "list[str]") -> Path:
    kwargs = dict(
        mode = "w",
        prefix = f".{req.stem}-filtered-",
        suffix = ".txt",
        delete = False,
        encoding = "utf-8",
    )
    try:
        tmp = tempfile.NamedTemporaryFile(dir = req.parent, **kwargs)
    except OSError:
        tmp = tempfile.NamedTemporaryFile(**kwargs)
    tmp.writelines(lines)
    tmp.close()
    return Path(tmp.name)


_X64_ROW = re.compile(r"^((?:pandas|pyarrow)[^;\n]*);.*platform_machine != \"ARM64\".*$", re.M)


def _x64_pins(req: Path) -> "Path | None":
    """x64 Python on Windows ARM64: use x64 pandas/pyarrow pins; Smart App Control may refuse new ARM64 files."""
    if _is_win_arm64_interpreter() or not _is_windows_arm64():
        return None
    text = req.read_text(encoding = "utf-8")
    pins = [row.rstrip() for row in _X64_ROW.findall(text)]
    if not pins:
        return None
    names = tuple(re.split(r"[<>=!~ ]", pin, maxsplit = 1)[0] for pin in pins)
    lines = [line for line in text.splitlines(keepends = True) if not line.startswith(names)]
    return _write_filtered(req, [*lines, *(f"{pin}\n" for pin in pins)])


def _effective_constraints() -> "tuple[Path, list[Path]]":
    path, temps = CONSTRAINTS, []
    if CONSTRAINTS.is_file():
        for rewrite in (_x64_pins, _datasets_pin_for_torchvision):
            rewritten = rewrite(path)
            if rewritten is not None:
                path = rewritten
                temps.append(rewritten)
    return path, temps


def _triton_windows_range(torch_version: str, win_arm64: bool) -> "str | None":
    """The triton-windows that setup.ps1 pairs with this torch (Get-TritonWindowsSpec, Get-TritonWindowsRocmSpec)."""
    found = re.match(r"2\.(\d+)\.(\d+).*?\+(cu|rocm)", torch_version)
    if not found:
        return None
    minor, patch, family = int(found[1]), int(found[2]), found[3]
    if family == "rocm":
        return ">=3.8,<3.9" if minor in (11, 12) else None
    ranges = {12: (7, 8), 13: (7, 8), 14: (8, 9), 15: (9, 10), 16: (9, 10)}
    if win_arm64:
        low, high = ranges.get(minor, (0, 0))
        if low < 8:
            return ">=3.8.0.post28"
        return f">={'3.8.0.post28' if low == 8 else f'3.{low}'},<3.{high}"
    if minor not in ranges:
        return "<3.7"
    if (minor, patch) == (12, 0):
        return ">=3.7,<3.7.1"
    return ">=3.{},<3.{}".format(*ranges[minor])


def _write_installer_constraints(target: str) -> None:
    """For install.sh and install.ps1's own resolve. The core pair is fixed, or uv could take an older one."""
    constraints, temps = _effective_constraints()
    try:
        text = [constraints.read_text(encoding = "utf-8")]
        for name in ("extras.txt", "extras-no-deps.txt", "studio.txt", "diffusers-pin.txt"):
            req = REQ_ROOT / name
            rewritten = _datasets_pin_for_torchvision(req)
            if rewritten is not None:
                temps.append(rewritten)
            text.append((rewritten or req).read_text(encoding = "utf-8"))
    finally:
        for temp in temps:
            temp.unlink(missing_ok = True)
    text += [f"{name}=={importlib.metadata.version(name)}" for name in ("unsloth", "unsloth-zoo")]
    if IS_WINDOWS:
        torch_version = _installed_distribution_version("torch") or ""
        triton = _triton_windows_range(torch_version, _is_win_arm64_interpreter())
        if triton:
            text.append(f"triton-windows{triton}")
    Path(target).write_text("\n".join(text) + "\n", encoding = "utf-8")


def _ensure_datasets_tolerates_torchvision() -> None:
    if not _torchvision_lacks_videoreader():
        return
    installed = _installed_distribution_version("datasets")
    if installed is None or _exact_distribution_spec_is_installed(_DATASETS_VIDEOREADER_SAFE_SPEC):
        return
    pip_install(
        "Installing datasets that tolerates torchvision 0.26+",
        "--no-cache-dir",
        _DATASETS_VIDEOREADER_SAFE_SPEC,
    )


def _shared_base_requirements() -> Path | None:
    if NO_TORCH:
        return None
    req = REQ_ROOT / "base.txt"
    try:
        text = req.read_text(encoding = "utf-8-sig")
    except OSError:
        return None
    for line in text.splitlines():
        if line.split("#", 1)[0].strip():
            return req
    return None


_UNSLOTH_ZOO_GIT_URL = "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo"


def _unsloth_zoo_ref() -> str:
    return os.environ.get("UNSLOTH_ZOO_REF", "").strip() or "main"


def _unsloth_zoo_git_spec() -> str:
    ref = os.environ.get("UNSLOTH_ZOO_REF", "").strip()
    return _UNSLOTH_ZOO_GIT_URL + ("@" + ref if ref else "")


def _remove_leftover_studio_package() -> None:
    if sys.prefix == sys.base_prefix:
        return
    site_packages = Path(sysconfig.get_path("purelib"))
    leftover = site_packages / "studio"
    if not leftover.is_dir() or os.path.lexists(leftover / "__init__.py"):
        return
    # A link is somebody's choice; leave its target.
    if leftover.resolve() != site_packages.resolve() / "studio":
        return
    try:
        # Another installed distribution may own a same-named namespace package.
        for dist in importlib.metadata.distributions(path = [str(site_packages)]):
            if re.search(r'^"?studio[/\\]', dist.read_text("RECORD") or "", re.I | re.M):
                return
        shutil.rmtree(leftover)
    except (OSError, ValueError) as error:
        _note(f"could not remove {leftover} ({error}) -- `unsloth` will not start until it is gone")


def _overlay_local_core_package(
    name: str,
    local_repo: str,
    *,
    strict: bool = True,
) -> bool:
    """strict=False only reports failure: metadata repair already removed records."""
    canonical = re.sub(r"[-_.]+", "-", name).lower()
    if canonical == "unsloth":
        step_label = f"overlaying local repo (editable): {local_repo}"
        install_label = "Overlaying local repo (editable)"
        args = ("-e", local_repo)
    elif canonical == "unsloth-zoo":
        zoo_ref = _unsloth_zoo_ref()
        step_label = f"overlaying unsloth-zoo from git {zoo_ref}"
        install_label = f"Overlaying unsloth-zoo from git {zoo_ref}"
        args = ("--force-reinstall", _unsloth_zoo_git_spec())
    else:
        return False
    _step(_LABEL, step_label)
    if strict:
        pip_install(install_label, "--no-cache-dir", "--no-deps", *args, constrain = False)
    elif not pip_install_try(install_label, "--no-cache-dir", "--no-deps", *args, constrain = False):
        return False
    if canonical == "unsloth":
        _remove_leftover_studio_package()
    return True


def _overlay_local_core_packages(local_repo: str) -> None:
    for name in ("unsloth", "unsloth-zoo"):
        _overlay_local_core_package(name, local_repo)


def _run_ok(label: str, cmd: list) -> bool:
    if VERBOSE:
        _step(_LABEL, f"{label}...", _dim)
    result = subprocess.run(
        cmd,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        env = _install_env_for_cmd(cmd),
        **_windows_hidden_subprocess_kwargs(),
    )
    if result.returncode != 0 and result.stdout:
        _safe_print(_redact_install_output(result.stdout))
    return result.returncode == 0


def _is_overlayable_core_package(name: str) -> bool:
    return re.sub(r"[-_.]+", "-", name).lower() in ("unsloth", "unsloth-zoo")


def _overlay_source_spec(name: str, local_repo: str) -> str:
    canonical = re.sub(r"[-_.]+", "-", name).lower()
    if canonical == "unsloth":
        return local_repo
    if canonical == "unsloth-zoo":
        return _unsloth_zoo_git_spec()
    return ""


def _rewrite_minimal_metadata(path: str, name: str) -> bool:
    """Fails closed without RECORD: stale files would stay importable."""
    path = os.fspath(path)
    if not os.path.isfile(os.path.join(path, "RECORD")):
        return False
    stem = os.path.basename(path.rstrip(os.sep)).removesuffix(".dist-info")
    _package, separator, version = stem.rpartition("-")
    if not separator or not version:
        return False
    try:
        with open(os.path.join(path, "METADATA"), "w", encoding = "utf-8") as handle:
            handle.write(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    except OSError:
        return False
    return True


class _QuarantinedMetadata:
    """pip fails with "cannot parse " on bad records: move them aside."""

    def __init__(self) -> None:
        self._holding = ""
        self._moved: list = []
        self._copied: list = []

    def _holding_dir(self) -> str:
        if not self._holding:
            self._holding = tempfile.mkdtemp(prefix = "unsloth_metadata_quarantine_")
        return self._holding

    def back_up(self, path) -> bool:
        """Back up first: failed staging must not leave a parseable record hiding repair."""
        path = os.fspath(path)
        if not os.path.exists(path):
            self._copied.append((path, None))
            return True
        target = os.path.join(self._holding_dir(), f"copy_{len(self._copied)}")
        try:
            shutil.copy2(path, target)
        except OSError:
            return False
        self._copied.append((path, target))
        return True

    def take(self, paths) -> bool:
        for path in paths:
            target = os.path.join(
                self._holding_dir(), f"{len(self._moved)}_{os.path.basename(path)}"
            )
            try:
                shutil.move(os.fspath(path), target)
            except OSError:
                return False
            self._moved.append((os.fspath(path), target))
        return True

    def forget_copies(self) -> None:
        self._copied.clear()

    def restore(self) -> None:
        while self._moved:
            original, target = self._moved.pop()
            try:
                shutil.move(target, original)
            except OSError:
                pass
        while self._copied:
            original, target = self._copied.pop()
            try:
                if target is None:
                    os.remove(original)
                else:
                    shutil.copy2(target, original)
            except OSError:
                pass
        self.discard()

    def discard(self) -> None:
        if self._holding:
            shutil.rmtree(self._holding, ignore_errors = True)
            self._holding = ""
        self._moved.clear()
        self._copied.clear()


def _restore_from_staged(
    name: str,
    staged: str,
    removed_any: bool,
    quarantine: "_QuarantinedMetadata | None" = None,
) -> None:
    if not (removed_any and staged):
        return
    if pip_install_try(
        f"Restoring {name} after an incomplete metadata repair",
        "--no-cache-dir",
        "--no-deps",
        "--force-reinstall",
        "--no-index",
        "--find-links",
        staged,
        name,
        # pip, not uv: uv rejects the unpinned name under UV_REQUIRE_HASHES.
        force_pip = True,
    ):
        # Don't restore the original over the fresh metadata.
        if quarantine is not None:
            quarantine.forget_copies()
        _safe_print(_red(f"   restored {name} from the staged replacement"), file = sys.stderr)
    else:
        _safe_print(
            _red(f"   {name} is no longer installed. Re-run the installer to restore it."),
            file = sys.stderr,
        )


def _requirement_args(requirement: str, staging: str) -> "list[str]":
    """pip takes --hash only in requirement files."""
    if "--hash=" not in requirement:
        return [requirement]
    path = os.path.join(staging, "requirement.txt")
    with open(path, "w", encoding = "utf-8") as handle:
        handle.write(requirement + "\n")
    return ["-r", path]


def _stage_replacement(name: str):
    requirement, overrides, build_options = name, {}, []
    offline_local = USE_UV and _uv_is_offline() and _is_local_source(name)
    if offline_local:
        # pip's isolated build fetches its backend even offline.
        build_options = ["--no-build-isolation"]
        overrides = {"PIP_NO_INDEX": "1"}
    if USE_UV and _uv_is_offline() and not _is_local_source(name):
        _safe_print(
            _red(
                "   UV_OFFLINE is set and pip has no offline mode, so repairing "
                f"{name} would have to reach the network; leaving the install alone."
            ),
            file = sys.stderr,
        )
        return None
    if USE_UV and not _is_direct_reference(name):
        plan = _uv_staging_plan(name)
        if plan is None:
            _safe_print(
                _red(
                    f"   uv could not resolve a replacement for {name}, so its source "
                    "cannot be preserved; leaving the install alone."
                ),
                file = sys.stderr,
            )
            return None
        requirement, overrides, build_options = plan
    cutoff_args = _uv_upload_cutoff_args()
    if cutoff_args is None:
        _safe_print(
            _red(
                "   UV_EXCLUDE_NEWER is set but this pip is too old to honour it "
                "(needs 25.3 for --uploaded-prior-to); leaving the install alone."
            ),
            file = sys.stderr,
        )
        return None
    staging = tempfile.mkdtemp(prefix = "unsloth_metadata_repair_")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        *cutoff_args,
        *build_options,
        "--wheel-dir",
        staging,
        *_requirement_args(requirement, staging),
    ]
    env = _install_env_for_cmd(cmd)
    if overrides:
        env = dict(env if env is not None else os.environ)
        env.update(overrides)
        env["PIP_CONFIG_FILE"] = _pip_config_without_sources(staging)
    result = subprocess.run(
        cmd,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        env = env,
        **_windows_hidden_subprocess_kwargs(),
    )
    if result.returncode == 0 and glob.glob(os.path.join(staging, "*.whl")):
        return staging
    if VERBOSE and result.stdout:
        _safe_print(_redact_install_output(result.stdout))
    shutil.rmtree(staging, ignore_errors = True)
    return None


def _core_package_names(package_name: str) -> "tuple[str, ...]":
    default = re.sub(r"[-_.]+", "-", package_name).lower() == "unsloth"
    return (package_name, "unsloth-zoo") if default else (package_name,)


def _repair_damaged_core_payload(
    package_names: "tuple[str, ...]",
    *,
    local_repo: str = "",
    require_present: bool = False,
) -> bool:
    """Judge by files on disk, not metadata or pip's exit code."""
    if local_repo:
        return True
    if require_present:
        for name in package_names:
            try:
                present = any(install_manifest.installed_versions(name))
            except Exception:
                continue
            if not present:
                _safe_print(
                    _red(
                        f"   {name} is not installed, so this environment cannot run. "
                        "Rerun the installer with the package index available."
                    ),
                    file = sys.stderr,
                )
                return False
    damaged: list[str] = []
    seen: set[str] = set()
    for name in package_names:
        canonical = re.sub(r"[-_.]+", "-", name).lower()
        if canonical in seen:
            continue
        seen.add(canonical)
        try:
            if install_manifest.damaged_payload_files(name, limit = 1, budget_seconds = 0.0):
                damaged.append(name)
        except Exception:
            continue
    still_damaged: list[str] = []
    for name in damaged:
        _step(_LABEL, f"{name} is missing installed files; reinstalling it", _dim)
        # --no-deps keeps torch out; uv's --reinstall is env-wide.
        pip_install_try(
            f"Reinstalling {name}",
            "--no-cache-dir",
            "--no-deps",
            "--reinstall-package",
            name,
            "--force-reinstall",
            name,
        )
        importlib.invalidate_caches()
        # Presence first: --force-reinstall uninstalls before installing.
        try:
            remaining = (
                []
                if any(install_manifest.installed_versions(name))
                else [f"{name} is no longer installed"]
            )
        except Exception:
            remaining = []
        try:
            remaining = remaining or install_manifest.damaged_payload_files(
                name, budget_seconds = 0.0
            )
        except Exception:
            pass
        if remaining:
            still_damaged.append(name)
            _safe_print(
                _red(
                    f"   {name} is still missing installed files after a reinstall "
                    f"({remaining[0]}). An unreachable or offline index cannot "
                    "replace them; rerun with the index available."
                ),
                file = sys.stderr,
            )
    return not still_damaged


def _repair_duplicate_core_metadata(
    package_names: "tuple[str, ...]",
    *,
    local_repo: str = "",
    ci_source_overlay: str = "",
) -> bool:
    """pip cannot parse bad records: remove them directly, staging the replacement first."""
    duplicates: list[tuple[str, int]] = []
    seen: set[str] = set()
    for name in package_names:
        canonical = re.sub(r"[-_.]+", "-", name).lower()
        if canonical in seen:
            continue
        seen.add(canonical)
        versions = install_manifest.installed_versions(name)
        record_count = len(versions)
        # A sole `~` backup reads as one version, yet pip and importlib skip it.
        if install_manifest.metadata_conflict(
            versions
        ) or install_manifest.pip_backup_metadata_paths(name):
            duplicates.append((name, record_count))

    repaired: list[str] = []
    staging_dirs: list[str] = []
    # A shared quarantine could restore stale records over a reinstall.
    quarantine = _QuarantinedMetadata()
    succeeded = False
    try:
        for name, record_count in duplicates:
            quarantine = _QuarantinedMetadata()
            _step(_LABEL, f"duplicate metadata for {name} detected; reinstalling it", _dim)
            invalid_paths = install_manifest.invalid_metadata_paths(name)
            # Rewrite METADATA beside intact RECORD; quarantine strands old-release modules.
            unrewritable = [
                path
                for path in invalid_paths
                if not (
                    quarantine.back_up(os.path.join(path, "METADATA"))
                    and _rewrite_minimal_metadata(path, name)
                )
            ]
            if unrewritable:
                _safe_print(
                    _red(
                        f"   the metadata for {name} at "
                        + ", ".join(os.path.basename(os.fspath(p)) for p in unrewritable)
                        + " cannot be read or rewritten, so the files that release owned "
                        "cannot be identified. Recreate the environment to repair it."
                    ),
                    file = sys.stderr,
                )
                return False
            # Move pip's ~ backup aside: staging can still fail.
            backups = install_manifest.pip_backup_metadata_paths(name)
            if backups and not quarantine.take(backups):
                _safe_print(
                    _red(f"   could not move pip's leftover backup for {name} aside"),
                    file = sys.stderr,
                )
                return False
            if invalid_paths or backups:
                _count_install_action()
                importlib.invalidate_caches()
                record_count = len(install_manifest.installed_versions(name))
            if invalid_paths and not record_count:
                _safe_print(
                    _red(
                        f"   no usable metadata record is left for {name}, so its "
                        "files cannot be removed safely. Recreate the environment "
                        "to repair it."
                    ),
                    file = sys.stderr,
                )
                return False

            canonical = re.sub(r"[-_.]+", "-", name).lower()
            source_repo = local_repo or (ci_source_overlay if canonical == "unsloth" else "")
            overlaid = bool(source_repo) and _is_overlayable_core_package(name)
            # Stage overlays too: git fetch or build can fail after record removal.
            staged = _stage_replacement(
                _overlay_source_spec(name, source_repo) if overlaid else name
            )
            if staged is None:
                _safe_print(
                    _red(
                        f"   could not fetch a replacement for {name}; leaving "
                        "the existing install in place"
                    ),
                    file = sys.stderr,
                )
                return False
            staging_dirs.append(staged)

            removed_any = False
            while record_count:
                _count_install_action()
                if not _run_ok(
                    f"Removing an installed metadata record for {name}",
                    [sys.executable, "-m", "pip", "uninstall", "-y", name],
                ):
                    _safe_print(
                        _red(f"   could not uninstall a metadata record for {name}"),
                        file = sys.stderr,
                    )
                    _restore_from_staged(name, staged, removed_any, quarantine)
                    return False
                importlib.invalidate_caches()
                remaining = len(install_manifest.installed_versions(name))
                if remaining >= record_count:
                    _safe_print(
                        _red(f"   could not remove every metadata record for {name}"),
                        file = sys.stderr,
                    )
                    _restore_from_staged(name, staged, removed_any, quarantine)
                    return False
                removed_any = True
                record_count = remaining

            restored = overlaid and _overlay_local_core_package(name, source_repo, strict = False)
            if not restored:
                restored = pip_install_try(
                    f"Repairing duplicate metadata for {name}",
                    "--no-cache-dir",
                    "--no-deps",
                    "--force-reinstall",
                    "--no-index",
                    "--find-links",
                    staged,
                    name,
                    # Force pip so uv hash policy cannot reject the built wheel.
                    force_pip = True,
                )
            if not restored:
                _safe_print(
                    _red(
                        f"   could not reinstall {name} after removing its duplicate "
                        "metadata; it is no longer installed. Re-run the installer "
                        "to restore it."
                    ),
                    file = sys.stderr,
                )
                return False
            repaired.append(name)
            quarantine.discard()

        importlib.invalidate_caches()
        unresolved = [
            name for name in repaired if not install_manifest.installed_version_probe(name)[0]
        ]
        if unresolved:
            _safe_print(
                _red(
                    "   package metadata is inconsistent after reinstall: " + ", ".join(unresolved)
                ),
                file = sys.stderr,
            )
            return False
        succeeded = True
        return True
    finally:
        for staging in staging_dirs:
            shutil.rmtree(staging, ignore_errors = True)
        if succeeded:
            quarantine.discard()
        else:
            quarantine.restore()


def _translate_pip_args_for_uv(args: tuple[str, ...]) -> list[str]:
    translated: list[str] = []
    for arg in args:
        if arg == "--no-cache-dir":
            continue
        elif arg == "--force-reinstall" and "--reinstall-package" in args:
            # uv's --reinstall would rebuild torch.
            continue
        elif arg == "--force-reinstall":
            translated.append("--reinstall")
        else:
            translated.append(arg)
    return translated


def _build_pip_cmd(args: tuple[str, ...]) -> list[str]:
    """Dropping --upgrade-package from pip's install command would no-op updates."""
    cmd = [sys.executable, "-m", "pip", "install"]
    upgrade: list[str] = []
    drop_next = ""
    for arg in args:
        if drop_next:
            if drop_next == "--upgrade-package":
                upgrade.append(arg)
            drop_next = ""
            continue
        if arg == "--upgrade-package":
            drop_next = arg
            continue
        if arg == "--reinstall-package":
            # pip's env-wide --force-reinstall is safe only with the caller's --no-deps.
            drop_next = arg
            continue
        cmd.append(arg)
    if upgrade:
        cmd += ["--upgrade", "--upgrade-strategy", "only-if-needed"]

        def _project(requirement: str) -> str:
            return _canonical_package_name(
                re.split(r"[<>=!~;\[ ]", _requirement_name(requirement), maxsplit = 1)[0]
            )

        named = {_project(arg) for arg in cmd if arg and not arg.startswith("-")}
        cmd += [name for name in upgrade if _project(name) not in named]
    return cmd


def _build_uv_cmd(args: tuple[str, ...]) -> list[str]:
    cmd = ["uv", "pip", "install"]
    if UV_NEEDS_SYSTEM:
        cmd.append("--system")
    cmd.extend(["--python", sys.executable])
    cmd.extend(_translate_pip_args_for_uv(args))
    # Never add --torch-backend on a pinned index: it defeats the pin.
    _tb = os.environ.get("UV_TORCH_BACKEND", "")
    if _tb and not _is_pinned_index_cmd(cmd):
        cmd.append(f"--torch-backend={_tb}")
    return cmd


def _pinned_cmd_and_env(cmd: "list[str]") -> "tuple[list[str], dict[str, str] | None]":
    env = _install_env_for_cmd(cmd)
    return cmd + _pinned_binary_policy_args(cmd, env), env


# Torch on AMD's per-arch indexes requires rocm, published only as an sdist.
_AMD_ARCH_INDEX_SDIST_ONLY_PACKAGES = ("rocm",)


def _pins_amd_arch_index(cmd: "list[str]") -> bool:
    for flag, value in zip(cmd, cmd[1:]):
        if flag in ("--index-url", "--default-index"):
            return value == _RX9000_INDEX_URL or bool(re.match(r"gfx\d", _torch_index_leaf(value)))
    return False


def _pinned_binary_policy_args(cmd: "list[str]", env: "dict[str, str] | None") -> "list[str]":
    """Pinned-index uv commands ignore config files and PIP_ONLY_BINARY, so pass policy in argv."""
    if not _is_pinned_index_cmd(cmd):
        return []
    parts = [part.strip() for part in (env or {}).get("PIP_ONLY_BINARY", "").split(",")]
    parts = [part for part in parts if part]
    if not parts:
        return []
    args: list[str] = []
    if cmd[:1] == ["uv"]:
        for part in parts:
            args.extend(["--only-binary", part])
    if not _pins_amd_arch_index(cmd):
        return args
    named = {_canonical_package_name(part) for part in parts}
    exempt = [
        name
        for name in _AMD_ARCH_INDEX_SDIST_ONLY_PACKAGES
        if _canonical_package_name(name) not in named
    ]
    return args + _sdist_only_build_args(*exempt)


# uv ranks --index-url lowest, so inherited index vars would defeat a pinned repair.
_UV_INDEX_ENV_VARS = (
    "UV_CONFIG_FILE",
    "UV_DEFAULT_INDEX",
    "UV_INDEX_URL",
    "UV_INDEX",
    "UV_EXTRA_INDEX_URL",
    "UV_TORCH_BACKEND",
    "UV_FIND_LINKS",
    "PIP_EXTRA_INDEX_URL",
    "PIP_FIND_LINKS",
    # PIP_NO_INDEX=1 makes pip ignore --index-url.
    "PIP_NO_INDEX",
    "PIP_INDEX_URL",
)


def _is_pinned_index_cmd(cmd: "list[str] | tuple[str, ...]") -> bool:
    return any(arg in ("--index-url", "--default-index") for arg in cmd)


_PM_HASH_ENV_VARS = (
    "UV_REQUIRE_HASHES",
    "PIP_REQUIRE_HASHES",
)

# UV_EXCLUDE_NEWER is cleared too: only uv reads it, so pip fallback could install past cutoff.
_PM_FORCE_SOURCE_ENV_VARS = (
    "UV_NO_BINARY",
    "UV_NO_BINARY_PACKAGE",
    "PIP_NO_BINARY",
    "UV_EXCLUDE_NEWER",
)


def _relaxed_pip_policy_env(cmd: "list[str]") -> "dict[str, str]":
    """Relax only hash mode, so pip.conf index and cert still apply."""
    if not _is_pip_subcommand(cmd, ("install", "download", "wheel")):
        return {}
    return {"PIP_REQUIRE_HASHES": "0"}


def _executable_stem(path: str) -> str:
    leaf = re.split(r"[\\/]", path)[-1]
    return leaf.split(".")[0].lower()


def _is_pip_subcommand(cmd: "list[str]", subcommands: "tuple[str, ...]") -> bool:
    args = list(cmd)
    if args[:1] == ["uv"]:
        return False
    if len(args) >= 3 and args[1] == "-m" and args[2] in ("pip", "pip3"):
        args = args[3:]
    elif args and _executable_stem(args[0]) in ("pip", "pip3"):
        args = args[1:]
    else:
        return False
    for arg in args:
        if arg in _PIP_SUBCOMMANDS:
            return arg in subcommands
    return False


_PIP_SUBCOMMANDS = frozenset(
    (
        "install",
        "download",
        "uninstall",
        "freeze",
        "inspect",
        "list",
        "show",
        "check",
        "config",
        "search",
        "cache",
        "index",
        "wheel",
        "hash",
        "completion",
        "debug",
        "help",
        "lock",
    )
)


def _uv_is_offline() -> bool:
    return _uv_env_flag("UV_OFFLINE")


def _uv_staging_plan(name: str) -> "tuple[str, dict[str, str]] | None":
    """Ask uv: translating uv config for pip could install a public package."""
    cmd = [
        "uv",
        "pip",
        "compile",
        "--no-deps",
        "--python",
        sys.executable,
        "--emit-index-url",
        "--emit-find-links",
        "--emit-index-annotation",
        "--emit-build-options",
        "--generate-hashes",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd,
            input = name.encode(),
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            **_windows_hidden_subprocess_kwargs(),
        )
    except OSError:
        return None
    if result.returncode != 0:
        if VERBOSE and result.stderr:
            _safe_print(_redact_install_output(result.stderr))
        return None
    requirement, origin = "", ""
    hashes: list[str] = []
    emitted: list[str] = []
    find_links: list[str] = []
    build_options: list[str] = []
    canonical = _canonical_package_name(name)
    for raw in (result.stdout or b"").decode("utf-8", "replace").splitlines():
        line = raw.strip()
        if line.startswith(("--index-url ", "--extra-index-url ")):
            emitted.append(line.split(" ", 1)[1].strip())
        elif line.startswith("--find-links "):
            find_links.append(line.split(" ", 1)[1].strip())
        elif line.startswith("--hash="):
            hashes.append(line.rstrip("\\").strip())
        elif line.startswith(("--no-binary ", "--only-binary ")):
            option, _, value = line.partition(" ")
            build_options.extend((option, value.strip()))
        elif line.startswith("# from "):
            # uv 0.10.7 drops userinfo from this annotation; match the emitted URL or get 401.
            origin = line[len("# from ") :].strip() or origin
        elif line and not line.startswith(("#", "-")):
            pinned = line.split(";", 1)[0].rstrip("\\").strip()
            if _canonical_package_name(_requirement_name(pinned)) == canonical:
                requirement = pinned
    if not requirement:
        return None
    # Replace pip's sources so unchecked indexes cannot serve.
    overrides = {
        "PIP_EXTRA_INDEX_URL": "",
        "PIP_NO_INDEX": "",
        "PIP_FIND_LINKS": " ".join(find_links),
    }
    index_url = _credentialed_index(origin, emitted)
    if index_url:
        overrides["PIP_INDEX_URL"] = index_url
    elif find_links:
        # Flat source with no index means no-index; keep pip off default PyPI.
        overrides["PIP_NO_INDEX"] = "1"
    for uv_name, pip_name in (
        ("UV_NO_BINARY", "PIP_NO_BINARY"),
        ("UV_ONLY_BINARY", "PIP_ONLY_BINARY"),
        ("UV_KEYRING_PROVIDER", "PIP_KEYRING_PROVIDER"),
    ):
        value = os.environ.get(uv_name, "").strip()
        if value and not os.environ.get(pip_name):
            overrides[pip_name] = value
    if hashes:
        requirement = " \\\n    ".join([requirement, *hashes])
    return requirement, overrides, build_options


_PIP_SOURCE_CONFIG_KEYS = ("index-url", "extra-index-url", "find-links", "no-index")


def _pip_config_without_sources(directory: str) -> str:
    """Empty PIP_EXTRA_INDEX_URL doesn't suppress pip.conf's, so drop source keys."""
    path = os.path.join(directory, "pip.conf")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "config", "list"],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"},
            **_windows_hidden_subprocess_kwargs(),
        )
    except OSError:
        result = None
    sections: dict[str, list[tuple[str, str]]] = {}
    if result is not None and result.returncode == 0:
        for line in _decode_pip_output(result.stdout or b"").splitlines():
            name, separator, raw = line.partition("=")
            if not separator or name.startswith(":env:"):
                continue
            section, _, option = name.strip().rpartition(".")
            if not section or option in _PIP_SOURCE_CONFIG_KEYS:
                continue
            try:
                value = ast.literal_eval(raw.strip())
            except (ValueError, SyntaxError):
                continue
            sections.setdefault(section, []).append((option, str(value).replace("\n", "\n    ")))
    with open(path, "w", encoding = "utf-8") as handle:
        for section, options in sections.items():
            handle.write(f"[{section}]\n")
            for option, value in options:
                handle.write(
                    f"{option} ={value}\n" if value.startswith("\n") else f"{option} = {value}\n"
                )
    return path


def _requirement_name(requirement: str) -> str:
    head = requirement.split("==", 1)[0]
    return head.split("@", 1)[0].strip()


def _canonical_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _strip_userinfo(url: str) -> str:
    scheme, separator, rest = url.partition("://")
    if not separator:
        return url
    authority, slash, tail = rest.partition("/")
    _credentials, at_sign, host = authority.rpartition("@")
    return f"{scheme}://{host}{slash}{tail}" if at_sign else url


def _credentialed_index(origin: str, emitted: "list[str]") -> str:
    """uv strips userinfo from `# from` annotations; pip needs the emitted URL or private indexes answer 401."""
    if origin:
        target = _strip_userinfo(origin).rstrip("/")
        matches = [url for url in emitted if _strip_userinfo(url).rstrip("/") == target]
        for url in matches:
            if _strip_userinfo(url) != url:
                return url
        if matches:
            return matches[0]
    return emitted[0] if emitted else ""


def _is_local_source(requirement: str) -> bool:
    return os.path.exists(requirement)


def _is_direct_reference(requirement: str) -> bool:
    return "://" in requirement or _is_local_source(requirement)


def _uv_upload_cutoff_args() -> "list[str] | None":
    """None means don't stage: pip below 25.3 can't honour UV_EXCLUDE_NEWER."""
    cutoff = os.environ.get("UV_EXCLUDE_NEWER", "").strip()
    if not cutoff:
        return []
    if not _pip_supports_upload_cutoff():
        return None
    return ["--uploaded-prior-to", cutoff]


@functools.lru_cache(maxsize = 1)
def _pip_supports_upload_cutoff() -> bool:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--help"],
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            **_windows_hidden_subprocess_kwargs(),
        )
    except OSError:
        return False
    return b"--uploaded-prior-to" in (result.stdout or b"")


def _install_env_for_cmd(cmd: "list[str]") -> "dict[str, str] | None":
    """Return an env with the uv index vars stripped for a pinned-index install.

    None (inherit env) when the command does NOT pin an index, so ordinary installs honour
    the user's mirror. Pinned ones also get UV_NO_CONFIG=1, since a discovered uv.toml
    outranks the CLI pin (#6898), and no blanket amnesty from the operator's policy: only
    the hash and no-binary variables go, for the reasons at their definitions.

    PIP_CONFIG_FILE stays at os.devnull, the ONLY way to stop a site or global pip.conf
    contributing (measured on pip 26.2: naming a real file suppresses the per-user file
    alone). What that removes is put back key by key by _pinned_pip_config_overrides().
    """
    if not _is_pinned_index_cmd(cmd):
        relaxed = _relaxed_pip_policy_env(cmd)
        if not relaxed:
            return None
        env = os.environ.copy()
        env.update(relaxed)
        return env
    env = os.environ.copy()
    for name in _UV_INDEX_ENV_VARS:
        env.pop(name, None)
    for name in _PM_HASH_ENV_VARS + _PM_FORCE_SOURCE_ENV_VARS:
        env.pop(name, None)
    for name, value in _pinned_pip_config_overrides(_pip_subcommand_of(cmd)).items():
        # Not setdefault: pip treats an empty env value as unset.
        if not env.get(name):
            env[name] = value
        elif name in _PINNED_PIP_ENV_ACCUMULATING:
            # pip applies env entries after the file's, so append, don't replace.
            env[name] = f"{value},{env[name]}"
    env["UV_NO_CONFIG"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


_PINNED_PIP_CONFIG_KEEP_KEYS = (
    "cert",
    "client-cert",
    "proxy",
    "trusted-host",
    "timeout",
    "retries",
    "keyring-provider",
    "only-binary",
)

_PINNED_PIP_CONFIG_GLOBAL_SECTION = "global"
_PINNED_PIP_CONFIG_DEFAULT_SECTION = "install"

# Only list-valued keys: collapsing newlines elsewhere corrupts paths.
_PINNED_PIP_CONFIG_SEPARATORS = {"trusted-host": " ", "only-binary": ","}

# trusted-host must not accumulate across sections: it would re-trust dropped hosts.
_PINNED_PIP_CONFIG_ACCUMULATING = frozenset({"only-binary"})
_PINNED_PIP_ENV_ACCUMULATING = frozenset(
    f"PIP_{option.upper().replace('-', '_')}" for option in _PINNED_PIP_CONFIG_ACCUMULATING
)

_PINNED_PIP_CONFIG_LISTING: "bytes | None" = None

_PINNED_PIP_CONFIG_TIMEOUT = 30
_PINNED_PIP_CONFIG_ATTEMPTS = 2


def _pip_subcommand_of(cmd: "list[str]") -> str:
    for name in ("install", "download", "wheel"):
        if _is_pip_subcommand(cmd, (name,)):
            return name
    return _PINNED_PIP_CONFIG_DEFAULT_SECTION


def _pinned_pip_config_overrides(
    subcommand: str = _PINNED_PIP_CONFIG_DEFAULT_SECTION,
) -> "dict[str, str]":
    global _PINNED_PIP_CONFIG_LISTING, _PINNED_PIP_CONFIG_ATTEMPTS
    if _PINNED_PIP_CONFIG_LISTING is not None:
        return _parse_pinned_pip_config(_PINNED_PIP_CONFIG_LISTING, subcommand)
    if _PINNED_PIP_CONFIG_ATTEMPTS <= 0:
        return {}
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "config", "list"],
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout = _PINNED_PIP_CONFIG_TIMEOUT,
            **_windows_hidden_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        _PINNED_PIP_CONFIG_ATTEMPTS -= 1
        return {}
    except (OSError, subprocess.SubprocessError):
        return {}
    if result.returncode != 0:
        return {}
    _PINNED_PIP_CONFIG_LISTING = result.stdout or b""
    return _parse_pinned_pip_config(_PINNED_PIP_CONFIG_LISTING, subcommand)


def _decode_pip_output(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False), "replace")


def _parse_pinned_pip_config(
    stdout: bytes, subcommand: str = _PINNED_PIP_CONFIG_DEFAULT_SECTION
) -> "dict[str, str]":
    sections = (_PINNED_PIP_CONFIG_GLOBAL_SECTION, subcommand)
    found: dict[str, dict[str, str]] = {}
    for line in _decode_pip_output(stdout).splitlines():
        name, separator, raw = line.partition("=")
        if not separator or name.startswith(":env:"):
            continue
        section, _, option = name.strip().rpartition(".")
        if section not in sections:
            continue
        if option not in _PINNED_PIP_CONFIG_KEEP_KEYS:
            continue
        try:
            value = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            continue
        separator_for_key = _PINNED_PIP_CONFIG_SEPARATORS.get(option)
        if separator_for_key is None:
            text = str(value).strip()
        else:
            text = separator_for_key.join(str(value).split())
        if text:
            found.setdefault(option, {})[section] = text
    overrides: dict[str, str] = {}
    for option, by_section in found.items():
        separator_for_key = _PINNED_PIP_CONFIG_SEPARATORS.get(option)
        present = [by_section[name] for name in sections if name in by_section]
        if option not in _PINNED_PIP_CONFIG_ACCUMULATING:
            value = present[-1]
        else:
            # Keep order and duplicates: a re-add after `:none:` must stay last.
            parts = [part for chunk in present for part in chunk.split(separator_for_key) if part]
            value = separator_for_key.join(parts)
        overrides[f"PIP_{option.upper().replace('-', '_')}"] = value
    return overrides


def pip_install_try(
    label: str,
    *args: str,
    req: Path | None = None,
    constrain: bool = True,
    force_pip: bool = False,
) -> bool:
    """Installs the same file the install-manifest gate audits."""
    _invalidate_torch_runtime_probe()
    _count_install_action()
    constraint_args_pip: list[str] = []
    constraint_args_uv: list[str] = []
    constraint_temps: list[Path] = []
    if constrain and CONSTRAINTS.is_file():
        constraints, constraint_temps = _effective_constraints()
        constraint_args_pip = ["-c", str(constraints)]
        constraint_args_uv = ["-c", _uv_safe_path(constraints)]

    actual_req = req
    temp_reqs: list[Path] = []
    if req is not None:
        actual_req, temp_reqs = _effective_requirements(req)
    temp_reqs.extend(constraint_temps)
    req_args_pip: list[str] = []
    req_args_uv: list[str] = []
    if actual_req is not None:
        req_args_pip = ["-r", str(actual_req)]
        req_args_uv = ["-r", _uv_safe_path(actual_req)]

    if USE_UV and not force_pip:
        cmd, env = _pinned_cmd_and_env(_build_uv_cmd(args) + constraint_args_uv + req_args_uv)
    else:
        cmd, env = _pinned_cmd_and_env(_build_pip_cmd(args) + constraint_args_pip + req_args_pip)

    if VERBOSE:
        _step(_LABEL, f"{label}...", _dim)
    try:
        result = subprocess.run(
            cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            env = env,
        )
    finally:
        for temp_req in temp_reqs:
            temp_req.unlink(missing_ok = True)
    if result.returncode == 0:
        if VERBOSE and result.stdout:
            _safe_print(_redact_install_output(result.stdout))
        _use_signed_copies()
        return True
    if VERBOSE and result.stdout:
        # pip/uv echo credentialed index URLs.
        _safe_print(_redact_install_output(result.stdout))
    return bool(
        _mirror_retry(
            args,
            result.stdout or b"",
            lambda *retry: pip_install_try(
                label, *retry, req = req, constrain = constrain, force_pip = force_pip
            ),
        )
    )


_PYTORCH_DEFAULT_WHL = "https://download.pytorch.org/whl"
_MIRROR_TRANSPORT_ERROR = re.compile(
    r"error sending request|timed out|network timeout|connection (reset|refused|closed|aborted)|"
    r"broken pipe|dns error|failed to lookup address|name resolution|nodename nor servname|"
    r"network is unreachable|error decoding response body|end of file before message length|"
    r"unexpected eof|tls handshake|sslerror|"
    r"certificate verify failed|server error|service unavailable|bad gateway|gateway time-?out|"
    r"too many requests|max retries exceeded|remotedisconnected|incompleteread",
    re.IGNORECASE,
)
_MIRROR_HOST_NAMES = (
    ("torch", re.compile(r"download(-r2)?\.pytorch\.org")),
    ("pypi", re.compile(r"pypi\.org|pythonhosted\.org")),
)
_MIRROR_NAMES = {"torch": "download.pytorch.org", "pypi": "PyPI", "unsynced": "The PyPI mirror"}
_MIRROR_UNSYNCED = re.compile(
    r"only \S+ (.* )?(is|are) available|no versions? of|not found in the package registry|"
    r"could not find a version that satisfies|no matching distribution found",
    re.IGNORECASE,
)
_failed_install_output = b""


def _mirror_retry(args: "tuple[str, ...]", output: bytes, rerun) -> "bool | None":
    global _PYTORCH_WHL_BASE
    if not os.environ.get("_UNSLOTH_MIRROR_SPARE", "").strip():
        return None
    text = output.decode("utf-8", "replace")
    torch = any(_PYTORCH_DEFAULT_WHL in arg for arg in args)
    if not _MIRROR_TRANSPORT_ERROR.search(text):
        if _is_pinned_index_cmd(args) or "--no-index" in args or not _MIRROR_UNSYNCED.search(text):
            return None
        host = "unsynced"
    else:
        pinned = _is_pinned_index_cmd(args) or any(
            arg in ("--find-links", "--no-index") or "://" in arg for arg in args
        )
        host = next((name for name, pattern in _MIRROR_HOST_NAMES if pattern.search(text)), None)
        if host is None and not re.search(r"https?://", text):
            host = "torch" if torch else "pypi"
        if host is None or (host == "torch" and not torch) or (host == "pypi" and pinned):
            return None
    spare = os.environ.get("_UNSLOTH_MIRROR_SPARE", "").split()
    entry = next((e for e in spare if e.split("|", 1)[0] == host), None)
    if entry is None:
        return None
    os.environ["_UNSLOTH_MIRROR_SPARE"] = " ".join(e for e in spare if e != entry)
    pairs = dict(pair.split("=", 1) for pair in entry.split("|")[1:])
    _step(
        "mirror",
        f"{_MIRROR_NAMES[host]} failed; retrying through {next(iter(pairs.values()))}",
        _warn,
    )
    saved = ({name: os.environ.get(name) for name in pairs}, _PYTORCH_WHL_BASE)
    os.environ.update(pairs)
    if host == "torch" and _PYTORCH_WHL_BASE == _PYTORCH_DEFAULT_WHL:
        _PYTORCH_WHL_BASE = pairs["UNSLOTH_PYTORCH_MIRROR"].rstrip("/")
    ok = False
    try:
        ok = rerun(*(arg.replace(_PYTORCH_DEFAULT_WHL, _PYTORCH_WHL_BASE) for arg in args))
    finally:
        if not ok:
            for name, value in saved[0].items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            _PYTORCH_WHL_BASE = saved[1]
    return ok


FEED_CEILING_MARKER = "unsloth_feed_ceiling.json"


def _no_torch_pair(
    unsloth_spec,
    zoo_spec,
    use_uv = True,
    uv_executable = "uv",
    install_env = None,
):
    """Resolve the pair from wheel metadata without resolving training dependencies."""
    import re
    import subprocess
    import sys
    import tempfile
    from importlib.metadata import distributions

    cache = {}

    def metadata(name, requirements):
        key = (name, tuple(requirements))
        if key in cache:
            return cache[key]
        with tempfile.TemporaryDirectory(prefix = "unsloth-pair-") as target:
            cmd = (
                [
                    uv_executable,
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--resolution",
                    "highest",
                ]
                if use_uv
                else [sys.executable, "-m", "pip", "install", "--upgrade"]
            )
            cmd += ["--no-deps", "--quiet", "--target", target, *requirements]
            try:
                result = subprocess.run(
                    cmd,
                    env = install_env,
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.DEVNULL,
                    timeout = 120,
                    **(
                        {"creationflags": subprocess.CREATE_NO_WINDOW}
                        if sys.platform == "win32"
                        else {}
                    ),
                )
                dist = (
                    next(
                        d
                        for d in distributions(path = [target])
                        if re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower() == name
                    )
                    if result.returncode == 0
                    else None
                )
                value = (dist.version, dist.requires or []) if dist else None
            except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
                value = None
        cache[key] = value
        return value

    if metadata("unsloth-zoo", [zoo_spec]) is None:
        zoo_spec = "unsloth-zoo"
    request, cap, seen = unsloth_spec, [], set()
    while True:
        unsloth = metadata("unsloth", [request, *cap])
        if unsloth is None:
            if request != "unsloth":
                request = "unsloth"
                continue
            return None
        version, requires = unsloth
        if version in seen or not re.fullmatch(r"[0-9][0-9A-Za-z.+!-]*", version):
            return None
        seen.add(version)
        zoo_requires = [r for r in requires if re.match(r"(?i)^unsloth[-_.]zoo\b", r)]
        zoo = metadata("unsloth-zoo", [zoo_spec, *zoo_requires])
        if zoo is not None:
            return version, zoo[0], int(request != unsloth_spec)
        cap = [f"unsloth<{version}"]


def _read_newest_unsloth() -> "str | None":
    argv = ["uv", "pip", "compile", "--python", sys.executable, "--no-deps"]
    argv += ["--resolution", "highest", "--no-header", "--no-annotate", "--quiet"]
    argv += ["--refresh-package", "unsloth", "--refresh-package", "unsloth-zoo"]
    try:
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "probe.txt"
            result = subprocess.run(
                [*argv, "--output-file", str(out), "-"],
                input = "unsloth\nunsloth-zoo\n",
                env = {**os.environ, "UV_HTTP_RETRIES": "1"},
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                text = True,
                timeout = 8,
                **_windows_hidden_subprocess_kwargs(),
            )
            if result.returncode != 0:
                return None
            found = re.search(r"(?m)^unsloth==([0-9][0-9A-Za-z.+!-]*)", out.read_text("utf-8"))
    except (OSError, subprocess.SubprocessError):
        return None
    return found.group(1) if found else None


def _warn_if_unsloth_stayed_behind(newest: "str | None") -> None:
    installed = newest and install_manifest.installed_version_probe("unsloth")[0]
    numbers = lambda version: [int(n) for n in re.findall("[0-9]+", version.split("+")[0])]  # noqa: E731
    if not installed or numbers(installed) >= numbers(newest):
        return
    _note(
        f"[WARN] unsloth {newest} is out, but {installed} stays installed: a package that the newer version needs "
        'is not available for this setup yet. Run "unsloth studio update" again later.',
        _warn,
    )


def _desktop_unsloth_spec(package_name: str) -> "tuple[str, str]":
    zoo_spec = "unsloth-zoo"
    desktop_min_ver = os.environ.get("UNSLOTH_DESKTOP_BACKEND_VERSION", "").strip()
    if package_name != "unsloth" or (not desktop_min_ver and not NO_TORCH):
        return package_name, zoo_spec
    spec = f"unsloth>={desktop_min_ver}" if desktop_min_ver else package_name
    marker = Path(sys.prefix) / FEED_CEILING_MARKER
    try:
        marker.unlink()
    except OSError:
        pass
    if NO_TORCH:
        pair = _no_torch_pair(
            spec,
            zoo_spec,
            use_uv = USE_UV,
            install_env = _install_env_for_cmd(
                ["uv", "pip", "install"] if USE_UV else [sys.executable, "-m", "pip", "install"]
            ),
        )
        if pair is None:
            raise RuntimeError(
                "Could not resolve a compatible unsloth / unsloth-zoo pair for no-torch mode"
            )
        available, zoo, lowered = pair
        if lowered and desktop_min_ver:
            _note(
                f"[WARN] your package index cannot meet {spec}; installing unsloth {available} + unsloth-zoo {zoo}",
                _warn,
            )
            try:
                marker.write_text(
                    json.dumps({"requested": desktop_min_ver, "available": available}) + "\n",
                    encoding = "utf-8",
                )
            except OSError:
                pass
        return f"unsloth=={available}", f"unsloth-zoo=={zoo}"
    if not USE_UV:
        return spec, zoo_spec

    def resolve(*requirements: str, deps: bool = False) -> "dict[str, str] | None":
        # --output-file overrides uv.toml's output-file setting.
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "probe.txt"
            argv = ["uv", "pip", "compile", "--python", sys.executable]
            argv += ["--python-platform", "x86_64-manylinux_2_28"] if deps else ["--no-deps"]
            argv += ["--resolution", "highest", "--no-header", "--no-annotate", "--quiet"]
            argv += ["--output-file", str(out), "-"]
            try:
                result = subprocess.run(
                    argv,
                    input = "\n".join(requirements) + "\n",
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.DEVNULL,
                    text = True,
                    timeout = 120,
                    **_windows_hidden_subprocess_kwargs(),
                )
                text = out.read_text(encoding = "utf-8") if result.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                return None
        if text is None:
            return None
        found = dict(
            re.findall(r"^(unsloth(?:-zoo)?)==([0-9][0-9A-Za-z.+!-]*)", text, re.MULTILINE)
        )
        return found or None

    def newest(requirement: str, name: str = "unsloth") -> "str | None":
        return (resolve(requirement) or {}).get(name)

    found = resolve(spec, zoo_spec, deps = True) or {}
    if found.get("unsloth"):
        return spec, (
            f"unsloth-zoo>={found['unsloth-zoo']}" if found.get("unsloth-zoo") else zoo_spec
        )
    requested_present = newest(spec) is not None
    zoo = newest(zoo_spec, "unsloth-zoo")
    available = newest(f"unsloth<={zoo}") if zoo else None
    if available is None:
        return spec, zoo_spec
    pair = resolve(f"unsloth>={available}", zoo_spec, deps = True) or {}
    if pair.get("unsloth") and pair.get("unsloth-zoo"):
        available, zoo = pair["unsloth"], pair["unsloth-zoo"]
    elif requested_present:
        return spec, zoo_spec
    try:
        from packaging.version import Version
        lowered = Version(available) < Version(desktop_min_ver)
    except Exception:  # noqa: BLE001 - unparseable: treat as lowered, as before
        lowered = True
    if lowered:
        _note(
            f"[WARN] your package index does not have {spec} with a matching unsloth-zoo yet; "
            f"installing unsloth {available} + unsloth-zoo {zoo}, the newest pair it has",
            _warn,
        )
        try:
            marker.write_text(
                json.dumps({"requested": desktop_min_ver, "available": available}) + "\n",
                encoding = "utf-8",
            )
        except OSError:
            pass
    return f"unsloth=={available}", f"unsloth-zoo=={zoo}"


_RUN_UV = None


def pip_install(
    label: str,
    *args: str,
    req: Path | None = None,
    constrain: bool = True,
) -> None:
    """Run a pip install command with uv if available, with pip fallback."""
    try:
        _pip_install_once(label, *args, req = req, constrain = constrain)
    except SystemExit:
        rerun = (
            lambda *retry: _pip_install_once(label, *retry, req = req, constrain = constrain) or True
        )
        if not _mirror_retry(args, _failed_install_output, rerun):
            raise
    _use_signed_copies()


def _pip_install_once(
    label: str,
    *args: str,
    req: Path | None = None,
    constrain: bool = True,
) -> None:
    global _failed_install_output
    _failed_install_output = b""
    _invalidate_torch_runtime_probe()
    _count_install_action()
    constraint_args_pip: list[str] = []
    constraint_args_uv: list[str] = []
    constraint_temps: list[Path] = []
    if constrain and CONSTRAINTS.is_file():
        constraints, constraint_temps = _effective_constraints()
        constraint_args_pip = ["-c", str(constraints)]
        constraint_args_uv = ["-c", _uv_safe_path(constraints)]

    actual_req = req
    temp_reqs: list[Path] = []
    if req is not None:
        actual_req, temp_reqs = _effective_requirements(req)
    temp_reqs.extend(constraint_temps)
    req_args_pip: list[str] = []
    req_args_uv: list[str] = []
    if actual_req is not None:
        req_args_pip = ["-r", str(actual_req)]
        req_args_uv = ["-r", _uv_safe_path(actual_req)]

    try:
        if USE_UV:
            uv_cmd, uv_env = _pinned_cmd_and_env(
                _build_uv_cmd(args) + constraint_args_uv + req_args_uv
            )
            if VERBOSE:
                _safe_print(f"   {label}...")
            result = (_RUN_UV or subprocess.run)(
                uv_cmd,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                env = uv_env,
                **_windows_hidden_subprocess_kwargs(),
            )
            if result.returncode == 0:
                # clean-machine-assert.sh greps this log for uv's "Building <pkg>==<ver>".
                if VERBOSE and result.stdout:
                    _safe_print(_redact_install_output(result.stdout))
                return
            _failed_install_output = result.stdout or b""
            if _woa_overrides_are_load_bearing():
                _step("error", f"{label} failed and pip cannot stand in for it", _red)
                _safe_print(
                    _red(
                        "   The Windows on ARM stack resolves through UV_OVERRIDE, which pip has no "
                        "equivalent for: overrides REPLACE a requirement, and pip constraints can "
                        "only narrow one."
                    )
                )
                _safe_print(
                    _red(
                        "   Falling back here would honour the released torch cap, which no "
                        "win_arm64 CUDA wheel satisfies, and pull back the packages that have no "
                        "win_arm64 build at all -- downgrading a working CUDA torch or failing "
                        "later, with nothing to say why."
                    )
                )
                _safe_print(_red("   Install uv and re-run, or re-run install.ps1."))
                _report_failed_command(label, result)
            if _TORCH_FREEZE_ACTIVE:
                _step("error", f"{label} failed and pip cannot stand in for it", _red)
                _safe_print(
                    _red(
                        "   torch is held on its installed release through UV_OVERRIDE, which pip "
                        "ignores: a pip fallback would downgrade it to the released cap."
                    )
                )
                _report_failed_command(label, result)
            _safe_print(_red(f"   uv failed, falling back to pip..."))
            if result.stdout:
                _safe_print(_redact_install_output(result.stdout))

        elif _TORCH_FREEZE_ACTIVE:
            _step("error", f"{label} needs uv to keep the installed torch", _red)
            _safe_print(
                _red(
                    "   Install uv and re-run, or set UNSLOTH_TORCH_UPGRADE=1 and re-run install.sh."
                )
            )
            sys.exit(1)
        elif _woa_overrides_are_load_bearing():
            _step("error", f"{label} needs uv on the Windows on ARM stack", _red)
            _safe_print(
                _red(
                    "   The native ARM64 resolve depends on UV_OVERRIDE, which pip cannot express. "
                    "Install uv and re-run, or re-run install.ps1."
                )
            )
            sys.exit(1)

        pip_cmd, pip_env = _pinned_cmd_and_env(
            _build_pip_cmd(args) + constraint_args_pip + req_args_pip
        )
        pip_label = f"{label} (pip)" if USE_UV else label
        result = run(pip_label, pip_cmd, check = False, env = pip_env)
        if result.returncode != 0:
            _failed_install_output += result.stdout or b""
            cleared = _purge_recordless_distributions(result.stdout)
            if not cleared:
                _report_failed_command(pip_label, result)
            _step(_LABEL, f"cleared half-written {', '.join(cleared)}, retrying...", _dim)
            run(pip_label, pip_cmd, env = pip_env)
    finally:
        for temp_req in temp_reqs:
            temp_req.unlink(missing_ok = True)


# -- Main install sequence ---------------------------------------------


# Apple's git shim pops a GUI install dialog without a toolchain.
_CLT_GIT_SHIM = "/usr/bin/git"


def _apple_silicon_hardware() -> bool:
    if not IS_MACOS:
        return False
    if platform.machine() == "arm64":
        return True
    try:
        answer = subprocess.run(
            ["sysctl", "-in", "hw.optional.arm64"],
            capture_output = True,
            text = True,
            timeout = 10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return answer.strip() == "1"


def _is_unarmed_clt_git_shim(exe: str) -> bool:
    if exe != _CLT_GIT_SHIM or not _apple_silicon_hardware():
        return False
    try:
        return (
            subprocess.run(
                ["xcode-select", "-p"],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                timeout = 30,
            ).returncode
            != 0
        )
    except (OSError, subprocess.SubprocessError):
        return True


def _has_working_git() -> bool:
    exe = shutil.which("git")
    if exe is None:
        return False
    if _is_unarmed_clt_git_shim(exe):
        return False
    try:
        return (
            subprocess.run(
                [exe, "--version"],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                timeout = 30,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


# The MLX stack, one place; test_mlx_install.py compares it with utils/mlx_repair.py's
# _MLX_INSTALL_SPECS.
def _mlx_version() -> str:
    return (
        "0.33.0"
        if sys.version_info >= (3, 11) and (_macos_release_major() or 0) >= 15
        else "0.32.5"
    )


_MLX_VERSION = _mlx_version()
_MLX_PINS: tuple[str, ...] = (f"mlx=={_MLX_VERSION}", f"mlx-metal=={_MLX_VERSION}")
# Oldest zoo mlx pin followed: 0.32.2 GQA-8 decode reused row 0's KV (mlx#4431).
_MLX_ZOO_PIN_FLOOR = "0.32.3"
# A range because mlx-lm 0.32 requires Python 3.11.
_MLX_LM_SPEC = "mlx-lm>=0.31.3,<=0.32.2"
_MLX_VLM_SPEC = "mlx-vlm>=0.6.4,<=0.8.6"
# Exact: grammar_constraint.py binds to this llguidance API.
_LLGUIDANCE_PIN = "llguidance==1.8.0"
_MLX_NAMES: tuple[str, ...] = tuple(spec.partition("==")[0] for spec in _MLX_PINS) + (
    "mlx-lm",
    "mlx-vlm",
)
# mflux is --no-deps so it can't move MLX pins; its failures never mark MLX broken.
_MFLUX_PIN = "mflux==0.24.0"
_MFLUX_PY310_PIN = "mflux==0.22.0"
_MLX_PILLOW_SPEC = "pillow>=13.0.0,<14"
_MLX_PILLOW_PY310_SPEC = "pillow>=12.3.0,<13"
_MLX_DIFFUSION_PINS: tuple[str, ...] = (
    _MFLUX_PIN if sys.version_info >= (3, 11) else _MFLUX_PY310_PIN,
)
_MLX_DIFFUSION_DEPS: tuple[str, ...] = (
    _MLX_PILLOW_SPEC if sys.version_info >= (3, 11) else _MLX_PILLOW_PY310_SPEC,
    "piexif>=1.1.3,<2",
    "platformdirs>=4,<5",
    "toml>=0.10.2,<1",
)


def _mlx_diffusion_engine_is_current() -> bool:
    if not all(_exact_distribution_spec_is_installed(spec) for spec in _MLX_DIFFUSION_PINS):
        return False
    try:
        from packaging.requirements import Requirement
        for spec in _MLX_DIFFUSION_DEPS:
            requirement = Requirement(spec)
            installed = _installed_distribution_version(requirement.name)
            if installed is None or not requirement.specifier.contains(installed, prereleases = True):
                return False
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return False
    return True


def _install_mlx_diffusion_engine() -> None:
    if not _full_deps_requested() and _mlx_diffusion_engine_is_current():
        return
    try:
        pip_install(
            "Installing the MLX image engine (mflux)",
            "--no-cache-dir",
            "--no-deps",
            *_MLX_DIFFUSION_PINS,
            *_MLX_DIFFUSION_DEPS,
        )
    except SystemExit:
        _note(
            f"{_MLX_DIFFUSION_PINS[0]} failed to install; image generation keeps its "
            "current engine (UNSLOTH_DIFFUSION_MLX has no effect)"
        )


def _mlx_vlm_spec_for_installed_zoo() -> str:
    return _mlx_spec_for_installed_zoo(_MLX_VLM_SPEC)


def _mlx_lm_spec_for_installed_zoo() -> str:
    return _mlx_spec_for_installed_zoo(_MLX_LM_SPEC)


def _mlx_spec_for_installed_zoo(spec: str) -> str:
    """mlx-vlm 0.7.1 beside an older zoo raises TypeError in Qwen3.5 VLM training."""
    declared = _zoo_declared_specifier(re.split(r"[<>=!~;\[ ]", spec, maxsplit = 1)[0])
    return f"{spec},{declared}" if declared else spec


_APPLE_SILICON_MARKERS = {"extra": "mlx", "sys_platform": "darwin", "platform_machine": "arm64"}


def _marker_applies(requirement) -> bool:
    try:
        return requirement.marker is None or requirement.marker.evaluate(_APPLE_SILICON_MARKERS)
    except Exception:  # noqa: BLE001 - a marker this packaging cannot evaluate
        return False


def _zoo_declared_specifier(name: str) -> str:
    try:
        from importlib.metadata import requires
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
    except ImportError:
        return ""
    try:
        declared = requires("unsloth_zoo") or ()
        wanted = canonicalize_name(name)
    except Exception:  # noqa: BLE001 - not installed, or unreadable metadata
        return ""
    for raw in declared:
        try:
            requirement = Requirement(raw)
        except Exception:  # noqa: BLE001 - a requirement string packaging cannot parse
            continue
        if (
            canonicalize_name(requirement.name) == wanted
            and str(requirement.specifier)
            and _marker_applies(requirement)
        ):
            return str(requirement.specifier)
    return ""


def _mlx_pins_for_installed_zoo() -> tuple[str, ...]:
    """zoo installs with deps, so a differing mlx pin is redone each update."""
    declared = _zoo_declared_specifier("mlx")
    if not declared.startswith("==") or any(c in declared for c in ",*"):
        return _MLX_PINS
    version = declared[2:].strip()
    try:
        from packaging.version import Version
        if Version(version) < Version(_MLX_ZOO_PIN_FLOOR):
            return _MLX_PINS
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return _MLX_PINS
    return (f"mlx=={version}", f"mlx-metal=={version}")


def _mlx_specs_for_installed_zoo() -> tuple[str, ...]:
    return (
        *_mlx_pins_for_installed_zoo(),
        _mlx_lm_spec_for_installed_zoo(),
        _mlx_vlm_spec_for_installed_zoo(),
    )


def _mlx_stack_is_current() -> bool:
    if not all(
        _exact_distribution_spec_is_installed(spec) for spec in _mlx_pins_for_installed_zoo()
    ):
        return False
    installed, installed_lm = (
        _installed_distribution_version(name) for name in ("mlx-vlm", "mlx-lm")
    )
    if not installed or not installed_lm:
        return False
    try:
        from packaging.requirements import Requirement
        if not Requirement(_mlx_lm_spec_for_installed_zoo()).specifier.contains(
            installed_lm,
            prereleases = True,
        ):
            return False
        if not Requirement(_mlx_vlm_spec_for_installed_zoo()).specifier.contains(
            installed,
            prereleases = True,
        ):
            return False
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return False
    return not _mlx_closure_unmet()


def _overridden_project_names() -> "set[str]":
    names: set[str] = set()
    try:
        text = _MLX_OVERRIDES.read_text(encoding = "utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError):
        return names
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        head = re.split(r"[<>=!~;\[ ]", line, maxsplit = 1)[0].strip()
        if head:
            names.add(install_manifest._canonical(head))
    return names


def _mlx_closure_unmet() -> bool:
    handle = None
    try:
        import tempfile as _tempfile  # noqa: PLC0415

        # mkstemp's open descriptor leaks and blocks unlink on Windows.
        _fd, _name = _tempfile.mkstemp(prefix = "unsloth-mlx-", suffix = ".txt", text = True)
        os.close(_fd)
        handle = Path(_name)
        handle.write_text(
            "\n".join(_mlx_specs_for_installed_zoo()) + "\n",
            encoding = "utf-8",
        )
        unmet = install_manifest.closure_unmet_requirements(handle, _installed_index())
        # The override file replaces a package's requirements; absent packages still count.
        overridden = _overridden_project_names()
        if overridden:
            unmet = [
                entry
                for entry in unmet
                if " " not in entry
                or install_manifest._canonical(entry.split(" ", 1)[0]) not in overridden
            ]
    except Exception:  # noqa: BLE001 - an audit that cannot run is a reason to run the step
        return True
    finally:
        if handle is not None:
            try:
                handle.unlink(missing_ok = True)
            except OSError:
                pass
    if unmet and VERBOSE:
        _note(f"MLX stack: {unmet[0]} is not satisfied -- running the step")
    return bool(unmet)


_MLX_HEALTH_PROBE = (
    "import json, sys;"
    "sys.path.insert(0, sys.argv[1]);"
    "from utils.mlx_repair import mlx_stack_blockers;"
    "print(json.dumps(mlx_stack_blockers()))"
)


_MLX_IMPORTED_DEPENDENCIES = (
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "numpy",
    "pillow",
    "protobuf",
    "sentencepiece",
)


def _mlx_health_fingerprint() -> dict:
    return {
        "pins": list(_mlx_specs_for_installed_zoo()),
        "python": _installer_python_tag(),
        "mlx_lm": _installed_distribution_version("mlx-lm") or "",
        "mlx_vlm": _installed_distribution_version("mlx-vlm") or "",
        "imports": {
            name: _installed_distribution_version(name) or "" for name in _MLX_IMPORTED_DEPENDENCIES
        },
    }


def _mlx_payload_present() -> bool:
    try:
        import importlib.metadata
        import importlib.util

        for name in ("mlx", "mlx_lm", "mlx_vlm", "transformers"):
            if importlib.util.find_spec(name) is None:
                return False
        for dist_name in ("mlx", "mlx-metal", "mlx-lm", "mlx-vlm"):
            if _recorded_payload_damaged(dist_name) is not False:
                return False
        # A truncated tokenizers keeps its version and metadata.
        for dist_name in _MLX_IMPORTED_DEPENDENCIES:
            if not _installed_distribution_version(dist_name):
                continue
            if _recorded_payload_damaged(dist_name) is not False:
                return False
        return True
    except Exception:  # noqa: BLE001 - not finding it is the probe's job to explain
        return False


def _recorded_payload_damaged(dist_name: str) -> "bool | None":
    """Read RECORD: Distribution.files drops missing paths on 3.13."""
    import csv
    import io

    dist = importlib.metadata.distribution(dist_name)
    record = dist.read_text("RECORD")
    if not record:
        return None
    for row in csv.reader(io.StringIO(record)):
        if len(row) < 3 or not row[0] or row[0].endswith(".pyc") or not row[2]:
            continue
        try:
            size = int(row[2])
        except ValueError:
            continue
        try:
            if os.stat(dist.locate_file(row[0])).st_size != size:
                return True
        except OSError:
            return True
    return False


def _report_mlx_stack_health(skipped: bool = False) -> None:
    """Out of process: a half-installed mlx can abort."""
    ready = "chat stack ready" if NO_TORCH else "training stack ready"
    fingerprint = _mlx_health_fingerprint()
    recorded = (_PASS_EVIDENCE or {}).get("mlx_health")
    if (
        skipped
        # A later step can move transformers and break the import with pins unchanged.
        and _INSTALL_ACTIONS == 0
        and isinstance(recorded, dict)
        and recorded.get("ok") is True
        and recorded.get("pins") == fingerprint["pins"]
        and recorded.get("python") == fingerprint["python"]
        and recorded.get("mlx_vlm") == fingerprint["mlx_vlm"]
        and recorded.get("imports") == fingerprint["imports"]
        and _mlx_payload_present()
    ):
        _step("mlx", ready)
        install_manifest.update_manifest(mlx_health = {**fingerprint, "ok": True})
        return
    backend = str(SCRIPT_DIR / "backend")
    try:
        probe = subprocess.run(
            [sys.executable, "-c", _MLX_HEALTH_PROBE, backend],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 180,
            **_windows_hidden_subprocess_kwargs(),
        )
        blockers = json.loads(probe.stdout.strip() or "null")
    except Exception as exc:  # noqa: BLE001 - advisory, never fail the install
        _step("mlx", f"could not verify the MLX stack ({exc})", _dim)
        return
    if blockers is None:
        _step("mlx", "could not verify the MLX stack", _dim)
        return
    # After manifest write, so a kill mid-probe can't lose a finished install.
    install_manifest.update_manifest(mlx_health = {**fingerprint, "ok": not blockers})
    if not blockers:
        _step("mlx", ready)
        return
    _step(
        "mlx",
        "MLX models will not load until this is resolved:"
        if NO_TORCH
        else "Train and Export will stay off until this is resolved:",
        _warn,
    )
    for blocker in blockers:
        _step("", blocker, _warn)


_FULL_DEPS_ENV = "UNSLOTH_STUDIO_FULL_DEPS"

# Counts each real install command and uninstall.
_INSTALL_ACTIONS = 0
_PASS_EVIDENCE: "dict | None" = None
_PASS_UNCONTENDED = True
# Only "ran" and "skipped" let the next run skip.
_STEP_RESULTS: "dict[str, str]" = {}
_AUDITED_STEPS: "dict[str, Path]" = {}
_CONSTRAINTS_CACHE: "tuple[int, list[str]] | None" = None


def _count_install_action() -> None:
    global _INSTALL_ACTIONS
    _INSTALL_ACTIONS += 1


def _full_deps_requested() -> bool:
    return os.environ.get(_FULL_DEPS_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _record_step(key: str, result: str) -> None:
    _STEP_RESULTS[key] = result


def _closure_record() -> "dict[str, list[str]]":
    record: dict[str, list[str]] = {}
    # Under PIP_NO_DEPS or a foreign UV_OVERRIDE, unmet dependencies are deliberate.
    if _foreign_resolver_inputs() or _foreign_uv_override_in_effect():
        return record
    previous = (_PASS_EVIDENCE or {}).get("known_unmet")
    if not isinstance(previous, dict):
        previous = {}
    for key, req in _AUDITED_STEPS.items():
        # Must not raise: runs while building write_manifest's arguments.
        temps: list[Path] = []
        try:
            effective, temps = _effective_requirements(req)
            unmet = install_manifest.closure_unmet_requirements(effective, _installed_index())
        except Exception:  # noqa: BLE001 - nothing recorded means nothing ignored next time
            unmet = ["<audit failed>"]
        finally:
            for temp in temps:
                try:
                    temp.unlink(missing_ok = True)
                except OSError:
                    pass
        audited = not any(entry.startswith("<") for entry in unmet)
        # Only version conflicts can be known conflicts; absent distributions are work to do.
        unmet = [entry for entry in unmet if entry.startswith("<") or " " in entry]
        if _STEP_RESULTS.get(key) == "skipped":
            # Keep only still-unmet entries, so the record can't hide a later loss.
            carried = list(previous.get(key) or []) if isinstance(previous.get(key), list) else []
            carried = [entry for entry in carried if " " in entry]
            if audited:
                carried = [entry for entry in carried if entry in unmet]
            if carried:
                record[key] = carried
            continue
        unmet = [entry for entry in unmet if not entry.startswith("<")]
        if unmet:
            record[key] = unmet
    return record


def _may_skip_on_evidence() -> bool:
    """Pin-shaped steps must ask this, or a satisfied pin outranks refused evidence."""
    return _PASS_EVIDENCE is not None and not _full_deps_requested()


_FOREIGN_RESOLVER_ENV = (
    "UV_CONSTRAINT",
    "UV_BUILD_CONSTRAINT",
    "PIP_CONSTRAINT",
    "PIP_NO_DEPS",
    "UV_NO_DEPS",
)


def _foreign_resolver_inputs() -> list:
    return [name for name in _FOREIGN_RESOLVER_ENV if (os.environ.get(name) or "").strip()]


def _foreign_uv_override_in_effect() -> bool:
    def is_ours(path: str) -> bool:
        # By content: a path with a space reaches uv as a renamed temp copy.
        try:
            return Path(path).read_bytes() == _WINDOWS_OVERRIDES.read_bytes()
        except OSError:
            return False

    value = " ".join(
        path for path in (os.environ.get("UV_OVERRIDE") or "").split(" ") if not is_ours(path)
    ).strip()
    if not value:
        return False

    def _canonical(path: str) -> str:
        try:
            return os.path.normcase(os.path.realpath(path))
        except (OSError, ValueError):
            return path

    bundled = {_canonical(str(_MLX_OVERRIDES))}
    try:
        bundled.add(_canonical(_uv_safe_path(_MLX_OVERRIDES)))
    except Exception:  # noqa: BLE001 - the short-path form is an optimisation, not evidence
        pass
    return _canonical(value) not in bundled


def _refuse_evidence(reason: str) -> None:
    if VERBOSE:
        _note(f"dependency pass evidence not used: {reason}")
    return None


def _plan_pass(package_name: str, local_repo: str, ci_source_overlay: str) -> "dict | None":
    """Run before remove_manifest, which drops last run's only evidence."""
    # Consume the parked copy before refusals, or a killed forced pass reuses it.
    manifest, manifest_error = None, False
    try:
        manifest = install_manifest.read_manifest()
        if not manifest:
            manifest = install_manifest.read_previous_manifest()
            if manifest:
                install_manifest.consume_previous_manifest()
    except Exception:  # noqa: BLE001 - an unreadable manifest is a full pass, never a crash
        manifest_error = True
    if _full_deps_requested():
        return _refuse_evidence("UNSLOTH_STUDIO_FULL_DEPS requested")
    if not _PASS_UNCONTENDED:
        return _refuse_evidence("another install is already running in this venv")
    if local_repo or ci_source_overlay or package_name != "unsloth":
        return _refuse_evidence("development install shape")
    if _foreign_uv_override_in_effect():
        return _refuse_evidence("a caller-supplied UV_OVERRIDE is in effect")
    foreign = _foreign_resolver_inputs()
    if foreign:
        return _refuse_evidence(f"caller-supplied resolver input in effect: {', '.join(foreign)}")
    if manifest_error:
        return _refuse_evidence("manifest unreadable")
    if not manifest or manifest.get("schema") != install_manifest.MANIFEST_SCHEMA:
        return _refuse_evidence("no manifest, or a schema this build does not read")
    inputs = manifest.get("pass_inputs")
    results = manifest.get("step_results")
    if not isinstance(inputs, dict) or not isinstance(results, dict):
        return _refuse_evidence("manifest written by a build that recorded no pass inputs")
    if manifest.get("python") != platform.python_version():
        return _refuse_evidence(
            f"python moved ({manifest.get('python')} -> {platform.python_version()})"
        )
    if manifest.get("platform") != f"{sys.platform}-{platform.machine()}":
        return _refuse_evidence(
            f"platform moved ({manifest.get('platform')} -> {sys.platform}-{platform.machine()})"
        )
    # The version can't tell GIL from free-threaded 3.14; the tag can.
    if manifest.get("installer_python_tag") != _installer_python_tag():
        return _refuse_evidence(
            f"interpreter ABI moved ({manifest.get('installer_python_tag')} -> "
            f"{_installer_python_tag()})"
        )
    # Absent is unknown, not False.
    if manifest.get("no_torch") is not bool(NO_TORCH):
        return _refuse_evidence(
            f"no-torch mode moved ({manifest.get('no_torch')} -> {bool(NO_TORCH)})"
        )
    if not NO_TORCH:
        # The flavour tag, not the index URL: only the tag is safe on disk.
        try:
            expected = _recordable_torch_flavor_tag(_expected_torch_flavor_tag())
        except Exception:  # noqa: BLE001 - a probe that did not answer buys a full pass
            return _refuse_evidence("torch flavour probe did not answer")
        if (manifest.get("expected_torch_tag") or "") != expected:
            return _refuse_evidence(
                f"torch flavour moved ({manifest.get('expected_torch_tag')!r} -> {expected!r})"
            )
    try:
        verified = install_manifest.verify_install(deep = True, manifest = manifest)
    except Exception as exc:  # noqa: BLE001
        return _refuse_evidence(f"deep verify raised {exc!r}")
    if not verified.get("ok"):
        return _refuse_evidence(
            f"deep verify failed ({verified.get('reason')}; missing {verified.get('missing')})"
        )
    return {
        "pass_inputs": inputs,
        "step_results": results,
        "pip_check_ok": manifest.get("pip_check_ok"),
        "mlx_health": manifest.get("mlx_health"),
        "known_unmet": manifest.get("known_unmet"),
        "known_unmet_index": manifest.get("known_unmet_index"),
    }


def _effective_requirements(req: Path) -> "tuple[Path, list[Path]]":
    temps: list[Path] = []
    actual = req
    if IS_WINDOWS and WINDOWS_SKIP_PACKAGES:
        actual = _filter_requirements(actual, WINDOWS_SKIP_PACKAGES)
        temps.append(actual)
    if _is_win_arm64_interpreter():
        # Pass the original file: the filtered copy lost the pinned rows.
        arm64_skip = _windows_arm64_skip_packages(req)
        if arm64_skip:
            actual = _filter_requirements(actual, arm64_skip)
            temps.append(actual)
    if NO_TORCH and NO_TORCH_SKIP_PACKAGES and req.name != "data-designer-deps.txt":
        actual = _filter_requirements(actual, NO_TORCH_SKIP_PACKAGES)
        temps.append(actual)
    if PLATFORM_LACKS_TORCHCODEC_WHEEL and not _wheelhouse_hosts("torchcodec"):
        actual = _filter_requirements(actual, {"torchcodec"})
        temps.append(actual)
    rewritten = _datasets_pin_for_torchvision(actual)
    if rewritten is not None:
        actual = rewritten
        temps.append(actual)
    return actual, temps


def _pass_input_key(path: Path) -> "str | None":
    try:
        return Path(path).resolve().relative_to(REQ_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _violated_constraints() -> "list[str]":
    global _CONSTRAINTS_CACHE
    if _CONSTRAINTS_CACHE is None or _CONSTRAINTS_CACHE[0] != _INSTALL_ACTIONS:
        temps: list[Path] = []
        try:
            constraints, temps = _effective_constraints()
            found = install_manifest.violated_constraints(constraints)
        except Exception:  # noqa: BLE001 - unreadable is a reason to install, not to crash
            found = ["<unreadable>"]
        finally:
            for temp in temps:
                temp.unlink(missing_ok = True)
        _CONSTRAINTS_CACHE = (_INSTALL_ACTIONS, found)
    return _CONSTRAINTS_CACHE[1]


_CLOSURE_INDEX_CACHE: "tuple[int, dict | None] | None" = None


def _installed_index_digest() -> "str | None":
    import hashlib

    index = _installed_index()
    if index is None:
        return None
    digest = hashlib.sha256()
    for name in sorted(index):
        # The HNSW pair is also installed at runtime, so it must not void evidence.
        if name in _HNSW_DISTRIBUTIONS:
            continue
        digest.update(f"{name}=={index[name][0]}\n".encode("utf-8"))
    return digest.hexdigest()


_HNSW_DISTRIBUTIONS = frozenset({"usearch", "numkong"})


def _installed_index() -> "dict | None":
    global _CLOSURE_INDEX_CACHE
    if _CLOSURE_INDEX_CACHE is None or _CLOSURE_INDEX_CACHE[0] != _INSTALL_ACTIONS:
        # importlib.metadata caches on mtime, possibly coarse.
        importlib.invalidate_caches()
        try:
            index = install_manifest.installed_dependency_index()
        except Exception:  # noqa: BLE001 - None is "cannot audit", which installs
            index = None
        _CLOSURE_INDEX_CACHE = (_INSTALL_ACTIONS, index)
    return _CLOSURE_INDEX_CACHE[1]


def _inputs_unchanged(keys: "list[str]") -> bool:
    recorded = (_PASS_EVIDENCE or {}).get("pass_inputs") or {}
    for key in keys:
        # A missing key against a None digest would read as unchanged.
        if key not in recorded:
            return False
        current = install_manifest.digest_file(REQ_ROOT / key)
        if current is None or recorded[key] != current:
            return False
    return True


def _local_plugin_payload_is_damaged(dist_name: str) -> bool:
    try:
        return bool(install_manifest.damaged_payload_files(dist_name, limit = 1))
    except Exception:  # noqa: BLE001
        return True


def _refuse_step(key: str, reason: str) -> bool:
    if VERBOSE:
        _note(f"{key}: {reason} -- running the step")
    return False


_INCLUDE_FLAGS = ("-r", "--requirement", "-c", "--constraint")


def _includes_another_requirements_file(req: Path) -> bool:
    try:
        text = req.read_text(encoding = "utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError):
        return True
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head = line.split()[0].split("=", 1)[0]
        if head in _INCLUDE_FLAGS or any(
            line.startswith(flag) for flag in ("-r", "-c", "--requirement", "--constraint")
        ):
            return True
    return False


def _requirements_satisfied(
    req: Path,
    *,
    no_deps: bool,
    label: str = "",
    constrain: bool = True,
) -> bool:
    if _PASS_EVIDENCE is None:
        return False
    key = _pass_input_key(req)
    if key is None:
        return _refuse_step(str(req), "not under the requirements root")
    if (_PASS_EVIDENCE.get("step_results") or {}).get(key) not in ("ran", "skipped"):
        return _refuse_step(key, "last run did not record this step")
    keys = [key]
    if constrain:
        keys.append("single-env/constraints.txt")
    if IS_MAC_ARM:
        keys.append("single-env/overrides-darwin-arm64.txt")
    if IS_WINDOWS:
        keys.append("single-env/overrides-win32.txt")
    if not _inputs_unchanged(keys):
        return _refuse_step(key, "an input file changed")
    importlib.invalidate_caches()
    temps: list[Path] = []
    try:
        effective, temps = _effective_requirements(req)
        if _includes_another_requirements_file(effective):
            # The digest does not cover -r includes, so refuse; no shipped file uses one.
            return _refuse_step(key, "the file includes another requirements file")
        missing = install_manifest.missing_requirements(effective)
        if missing:
            return _refuse_step(key, f"not installed or outside the pin: {missing[:5]}")
        if not no_deps:
            unmet = install_manifest.closure_unmet_requirements(effective, _installed_index())
            # Ignore previously unmet entries only on the same installed set.
            known: set = set()
            if _PASS_EVIDENCE.get("known_unmet_index") == _installed_index_digest():
                known = set((_PASS_EVIDENCE.get("known_unmet") or {}).get(key) or [])
            unmet = [entry for entry in unmet if entry not in known]
            if unmet:
                if VERBOSE:
                    _note(f"{key}: {unmet[0]} is not satisfied -- running the step")
                return False
    except Exception as exc:  # noqa: BLE001
        return _refuse_step(key, f"audit raised {exc!r}")
    finally:
        for temp in temps:
            try:
                temp.unlink(missing_ok = True)
            except OSError:
                pass
    if constrain and _violated_constraints():
        return _refuse_step(key, f"constraints violated: {_violated_constraints()[:5]}")
    return True


def _skip_step(
    req: Path,
    progress_label: str,
    *,
    no_deps: bool,
    constrain: bool = True,
    extra_check = None,
    superseded: bool = False,
) -> bool:
    """superseded: a later step installed a build this pin can't describe."""
    key = _pass_input_key(req) or str(req)
    if not no_deps and _pass_input_key(req) is not None:
        _AUDITED_STEPS[key] = req
    if superseded:
        _progress(f"{progress_label} (superseded, skipped)")
        _record_step(key, "skipped")
        return True
    satisfied = _requirements_satisfied(req, no_deps = no_deps, constrain = constrain)
    if satisfied and extra_check is not None:
        satisfied = bool(extra_check())
    _progress(f"{progress_label} (satisfied, skipped)" if satisfied else progress_label)
    _record_step(key, "skipped" if satisfied else "ran")
    return satisfied


def _direct_reference_in_requirements(req: Path) -> "tuple[str, str, str] | None":
    """The `#` fragment is part of the URL: `#subdirectory=` picks the package."""
    try:
        lines = req.read_text(encoding = "utf-8-sig").splitlines()
    except (OSError, ValueError):
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "git+" not in stripped:
            continue
        rest = stripped.partition("git+")[2]
        base, _, fragment = rest.partition("#")
        # The last "@" in the PATH: git+ssh userinfo has "@" and branches may contain "/".
        scheme, separator, remainder = base.partition("://")
        netloc, slash, path = remainder.partition("/") if separator else ("", "", base)
        cut = path.rfind("@")
        if cut == -1:
            revision = ""
        else:
            revision = path[cut + 1 :]
            path = path[:cut]
        url = f"{scheme}://{netloc}{slash}{path}" if separator else path
        subdirectory = ""
        for part in fragment.split("&"):
            key, sep, value = part.partition("=")
            if sep and key.strip() == "subdirectory":
                subdirectory = value.strip()
        return url, revision, subdirectory
    return None


_COMMIT_REVISION_RE = re.compile(r"[0-9a-fA-F]{7,40}")

_GITHUB_ARCHIVE_HOSTS = ("github.com", "www.github.com")


def _github_archive_url(
    url: str,
    revision: str,
    subdirectory: str = "",
) -> "str | None":
    if subdirectory:
        return None
    if len(revision) != 40 or not _COMMIT_REVISION_RE.fullmatch(revision):
        return None
    scheme, separator, remainder = url.partition("://")
    if not separator or scheme.lower() not in ("http", "https"):
        return None
    netloc, _, path = remainder.partition("/")
    if netloc.lower() not in _GITHUB_ARCHIVE_HOSTS:
        return None
    path = path.strip("/")
    if path.endswith(".git"):
        path = path[: -len(".git")]
    owner, slash, repo = path.partition("/")
    if not (owner and slash and repo) or "/" in repo:
        return None
    return f"https://github.com/{owner}/{repo}/archive/{revision.lower()}.zip"


def _vcs_url_key(url: str) -> str:
    """uv drops the trailing slash and ".git" from URLs in direct_url.json."""
    url = url.rstrip("/")
    return url[: -len(".git")] if url.endswith(".git") else url


def _direct_reference_is_installed(req: Path, dist_name: str) -> bool:
    wanted = _direct_reference_in_requirements(req)
    if wanted is None:
        return False
    url, revision, subdirectory = wanted
    payload = _recorded_direct_url(dist_name)
    if payload is None:
        return False
    vcs = payload.get("vcs_info")
    if not isinstance(vcs, dict):
        archive = _github_archive_url(url, revision, subdirectory)
        return (
            archive is not None
            and isinstance(payload.get("archive_info"), dict)
            and str(payload.get("url") or "") == archive
        )
    if not (
        _vcs_url_key(str(payload.get("url") or "")) == _vcs_url_key(url)
        and str(payload.get("subdirectory") or "") == subdirectory
    ):
        return False
    commit_id = str(vcs.get("commit_id") or "").strip().lower()
    # Installed from a branch that stood at the pinned commit: the same build.
    if len(revision) == 40 and commit_id == revision.lower():
        return True
    if str(vcs.get("requested_revision") or "") != revision:
        return False
    if _COMMIT_REVISION_RE.fullmatch(revision):
        return True
    # A branch can move: ask the remote; keep the build if unreachable.
    if not _COMMIT_REVISION_RE.fullmatch(commit_id or "x"):
        return False
    remote = _git_remote_commit(url, revision)
    if remote is None:
        _note(
            f"{dist_name}: {url} ({revision}) is unreachable -- keeping the installed build "
            f"{commit_id[:12]}",
            _dim,
        )
        return True
    return remote == commit_id or remote.startswith(commit_id) or commit_id.startswith(remote)


def _payload_recorded_intact(dist_name: str) -> bool:
    try:
        return _recorded_payload_damaged(dist_name) is False
    except Exception:  # noqa: BLE001 - not installed, or unreadable, is not intact
        return False


def _triton_kernels_step() -> None:
    req = REQ_ROOT / "triton-kernels.txt"
    if not _has_working_git():
        _progress("triton kernels (skipped, no git)")
        _note("no working git -- skipping triton kernels (training speedup only)")
        return
    asked: dict = {}

    def _ref_current() -> bool:
        asked["current"] = _direct_reference_is_installed(req, "triton_kernels")
        return asked["current"]

    if _skip_step(req, "triton kernels", no_deps = True, constrain = False, extra_check = _ref_current):
        return
    if "current" not in asked:
        _ref_current()
    # Provenance is not enough: dist-info can outlive triton_kernels/.
    if (
        asked["current"]
        and not _full_deps_requested()
        and _payload_recorded_intact("triton_kernels")
    ):
        _note("triton kernels: the installed build is what the requirement's ref points at -- kept")
        _record_step(_pass_input_key(req) or str(req), "skipped")
        return
    pip_install(
        "Installing triton kernels",
        "--no-deps",
        "--no-cache-dir",
        req = req,
        constrain = False,
    )


ZIGLANG_SPEC = "ziglang>=0.13.0"
USER_CC_FALLBACK_ENV = "UNSLOTH_USER_CC_FALLBACK"
_ZIG_SHIM_NAME = "unsloth-zig-cc"
_ZIG_REQUESTED_MARKER = ".unsloth-ziglang-requested"


def _host_has_c_compiler() -> bool:
    cc = (os.environ.get("CC") or "").strip()
    # An update from Studio inherits the zig shim in CC, not a compiler.
    return bool(
        (cc and os.path.basename(cc) != _ZIG_SHIM_NAME)
        or shutil.which("gcc")
        or shutil.which("clang")
        or shutil.which("cc")
    )


def _fetch_python_headers(version: str, target: Path) -> bool:
    # Free-threaded or debug ABIs differ; outside a venv the folder isn't ours.
    if (
        not USE_UV
        or sys.implementation.name != "cpython"
        or sysconfig.get_config_var("Py_GIL_DISABLED")
        or sysconfig.get_config_var("Py_DEBUG")
        or sys.prefix == sys.base_prefix
    ):
        return False
    # No ~/.local/bin link; one retry so a dead network does not stall.
    env = {**os.environ, "UV_PYTHON_INSTALL_BIN": "0", "UV_HTTP_RETRIES": "1"}
    half = target.with_name(f".{target.name}.new")
    try:
        # python-preference = only-system empties this offline list; `install` ignores it.
        ask = ["uv", "python", "list", "--only-downloads", f"cpython-{version}"]
        offered = subprocess.run(
            ask, env = env, stdout = subprocess.PIPE, stderr = subprocess.DEVNULL, timeout = 60
        )
        if offered.returncode != 0 or not offered.stdout.strip():
            return False
        with tempfile.TemporaryDirectory(prefix = "unsloth-python-") as tmp:
            cmd = ["uv", "python", "install", "--install-dir", tmp, f"cpython-{version}"]
            done = subprocess.run(
                cmd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, timeout = 300
            )
            if VERBOSE and done.stdout:
                _safe_print(_redact_install_output(done.stdout))
            found = sorted(Path(tmp).glob(f"cpython-{version}.*/include/python{version}/Python.h"))
            if done.returncode != 0 or not found:
                return False
            shutil.rmtree(half, ignore_errors = True)
            shutil.copytree(found[0].parent, half)
        shutil.rmtree(target, ignore_errors = True)
        half.replace(target)
        return True
    except (OSError, shutil.Error, subprocess.SubprocessError):
        shutil.rmtree(half, ignore_errors = True)
        return False


def _ensure_python_headers() -> None:
    include = sysconfig.get_paths().get("include") or ""
    if not IS_LINUX or os.path.isfile(os.path.join(include, "Python.h")):
        return
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    # core/_linux_cc.py hands this folder to Triton.
    target = Path(sys.prefix) / "include" / f"unsloth-python{version}"
    if (target / "Python.h").is_file():
        return
    if (_probe_installed_torch_version() or "").endswith("+cpu"):
        return
    if _fetch_python_headers(version, target):
        _note(
            f"added the C headers of Python {version} to Studio's environment for the GPU kernels"
        )
        return
    _note(
        f"Python.h is missing, so the faster GPU kernels stay off -- install python{version}-dev "
        "(Ubuntu / Debian) or python3-devel (Fedora)"
    )


def _zig_has_compiled() -> bool:
    """zig's cache has this folder after a compile; the shim, written each start, is no proof."""
    cache = os.environ.get("ZIG_GLOBAL_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "zig"
    )
    return os.path.isdir(os.path.join(cache, "o"))


def _ensure_user_c_compiler() -> None:
    _ensure_python_headers()
    if not IS_LINUX:
        return
    choice = (os.environ.get(USER_CC_FALLBACK_ENV) or "").strip().lower()
    has_compiler = _host_has_c_compiler()
    requested = Path(sys.prefix) / _ZIG_REQUESTED_MARKER
    if choice in ("0", "off", "false", "no"):
        if not has_compiler:
            _note("no C compiler, and the user-level fallback is off -- Triton kernels need gcc")
        return
    installed = _installed_distribution_version("ziglang")
    if choice and not has_compiler:
        with contextlib.suppress(OSError):
            requested.touch()
        if not installed and not pip_install_try(
            "Installing a user-level C compiler", ZIGLANG_SPEC, constrain = False
        ):
            _note(
                "could not install ziglang -- install gcc (sudo apt install gcc) for Triton kernels"
            )
        return
    if installed and (has_compiler or not (requested.exists() or _zig_has_compiled())):
        if _uninstall_distribution("ziglang"):
            _note("removed ziglang (400 MB), which nothing used -- Studio gets it again if needed")
            installed = None
    if not has_compiler and not installed:
        _note(
            "no C compiler found -- Studio downloads one (ziglang, about 100 MB) when a GPU kernel first "
            f"needs it; {USER_CC_FALLBACK_ENV}=1 installs it now"
        )


DIFFUSERS_MAIN_ENV = "UNSLOTH_DIFFUSERS_MAIN"

# Diffusers main needs 3.11+ (huggingface/diffusers 15030).
DIFFUSERS_MAIN_MIN_PYTHON = (3, 11)


def _diffusers_main_requested() -> bool:
    value = (os.environ.get(DIFFUSERS_MAIN_ENV) or "").strip().lower()
    return value not in ("0", "false", "no", "off")


def _diffusers_main_resident(req: "Path | None" = None) -> bool:
    """Check disk too: direct_url.json survives a deleted tree."""
    if req is None:
        req = REQ_ROOT / "diffusers-main.txt"
    return _direct_reference_is_installed(req, "diffusers") and _payload_recorded_intact(
        "diffusers"
    )


def _diffusers_main_supersedes_release() -> bool:
    if _full_deps_requested():
        return False
    return _diffusers_main_requested() and _diffusers_main_resident()


def _diffusers_main_active(req: "Path | None" = None) -> bool:
    if req is None:
        req = REQ_ROOT / "diffusers-main.txt"
    return _direct_reference_in_requirements(req) is not None


def _diffusers_release_target() -> "str | None":
    try:
        from packaging.requirements import Requirement
        text = (REQ_ROOT / "diffusers-pin.txt").read_text(encoding = "utf-8-sig")
    except (ImportError, OSError, ValueError):
        return None
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            requirement = Requirement(line)
        except Exception:  # noqa: BLE001
            continue
        if requirement.name.lower() != "diffusers":
            continue
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        for spec in requirement.specifier:
            if spec.operator == "==":
                return spec.version
    return None


def _diffusers_release_behind() -> bool:
    """Resident diffusers older than diffusers-pin.txt's ``==``; a git / zip / checkout build is judged on
    its release number (0.41.0.dev0 reads as 0.41.0), an index prerelease is not."""
    target = _diffusers_release_target()
    installed = _installed_distribution_version("diffusers")
    if target is None or installed is None:
        return False
    direct = _recorded_direct_url("diffusers") or {}
    built = any(k in direct for k in ("vcs_info", "archive_info", "dir_info"))
    try:
        from packaging.version import Version
        have = Version(installed)
        return (Version(have.base_version) if built else have) < Version(target)
    except Exception:  # noqa: BLE001 - no packaging, or a version it cannot parse
        return False


_ARCHIVE_SHA256_RE = re.compile(r"#\s*archive-sha256:\s*([0-9a-fA-F]{64})")


def _archive_sha256_in_requirements(req: Path) -> "str | None":
    """The ``# archive-sha256:`` digest *req* pins for its zip, or None unless exactly one."""
    try:
        text = req.read_text(encoding = "utf-8-sig")
    except (OSError, ValueError):
        return None
    found = [
        m.group(1).lower()
        for m in (_ARCHIVE_SHA256_RE.fullmatch(line.strip()) for line in text.splitlines())
        if m
    ]
    return found[0] if len(found) == 1 else None


def _diffusers_main_archive(req: Path) -> "str | None":
    wanted = _direct_reference_in_requirements(req)
    archive = _github_archive_url(*wanted) if wanted is not None else None
    digest = _archive_sha256_in_requirements(req)
    if archive is None or digest is None:
        return None
    return f"{archive}#sha256={digest}"


def _diffusers_main_needs_dependency_pass() -> bool:
    """A recorded failure keeps the fast path: no github.com retry each update."""
    req = REQ_ROOT / "diffusers-main.txt"
    if not req.is_file() or not _diffusers_main_active(req):
        # Versions only: 11b skips same-version damage, so checking it forces a pass every update.
        return _diffusers_release_behind() or _installed_distribution_version("diffusers") is None
    if not _diffusers_main_requested():
        return _diffusers_main_resident(req)
    if sys.version_info < DIFFUSERS_MAIN_MIN_PYTHON:
        return False
    if not _has_working_git() and _diffusers_main_archive(req) is None:
        return False
    if _diffusers_main_resident(req):
        return False
    try:
        manifest = install_manifest.read_manifest() or {}
        last = (manifest.get("step_results") or {}).get("diffusers-main.txt")
    except Exception:  # noqa: BLE001 - an unreadable manifest is no record of a failed try
        last = None
    return last != "failed"


# Only the startup repair reads this failure, so an explicit update retries.
_DIFFUSERS_MAIN_REPAIR_KEY = "diffusers_main_repair"


def _startup_repair_failed() -> bool:
    try:
        return (install_manifest.read_manifest() or {}).get(_DIFFUSERS_MAIN_REPAIR_KEY) == "failed"
    except Exception:  # noqa: BLE001 - an unreadable manifest is no record of a failed try
        return False


_REPAIR_LOCK_POLL_S = 5

# Not the git key, so a github.com failure cannot block the PyPI release.
_DIFFUSERS_RELEASE_REPAIR_KEY = "diffusers_release_repair"


def _release_repair_failed() -> bool:
    try:
        manifest = install_manifest.read_manifest() or {}
        return manifest.get(_DIFFUSERS_RELEASE_REPAIR_KEY) == "failed"
    except Exception:  # noqa: BLE001 - an unreadable manifest is no record of a failed try
        return False


def _repair_diffusers_release() -> int:
    """11b alone for the startup self-heal, pass lock held: 0 installed, 1 nothing to do, 2 failed."""
    global USE_UV, _STEP, _TOTAL
    direct = _recorded_direct_url("diffusers") or {}
    # A git, zip or checkout build is the user's: never replace it.
    if any(k in direct for k in ("vcs_info", "archive_info", "dir_info")):
        return 1
    if not _diffusers_release_behind() or _release_repair_failed():
        return 1
    USE_UV = _bootstrap_uv()
    _STEP, _TOTAL = 0, 1
    _progress("diffusers pin")
    installed = pip_install_try(
        "Installing the pinned Diffusers release",
        "--no-cache-dir",
        req = REQ_ROOT / "diffusers-pin.txt",
    )
    importlib.invalidate_caches()
    if installed and not _diffusers_release_behind():
        return 0
    install_manifest.update_manifest(**{_DIFFUSERS_RELEASE_REPAIR_KEY: "failed"})
    return 2


def _repair_diffusers_main() -> int:
    """Exit codes: 0 installed, 1 nothing to do, 2 failed."""
    import time

    global USE_UV, _STEP, _TOTAL
    while True:
        with install_manifest.pass_lock() as uncontended:
            # Lock even for "nothing to do": a peer may be rewriting diffusers.
            if uncontended:
                if not _diffusers_main_active():
                    return _repair_diffusers_release()
                if (
                    not _diffusers_main_requested()
                    or not _diffusers_main_needs_dependency_pass()
                    or _startup_repair_failed()
                ):
                    return 1
                USE_UV = _bootstrap_uv()
                _STEP, _TOTAL = 0, 1
                _diffusers_main_step()
                if _diffusers_main_resident():
                    return 0
                install_manifest.update_manifest(**{_DIFFUSERS_MAIN_REPAIR_KEY: "failed"})
                return 2
        time.sleep(_REPAIR_LOCK_POLL_S)


_PREFETCH_SCRATCH_PREFIX = "unsloth-diffusers-prefetch-"


def _prefetch_diffusers_main() -> int:
    """Fetches into uv's cache; safe to kill since --target is scratch."""
    import time

    global USE_UV
    req = REQ_ROOT / "diffusers-main.txt"
    release = not _diffusers_main_active(req)
    if release:
        if not _diffusers_release_behind() or _release_repair_failed():
            return 1
    elif (
        not req.is_file()
        or not _diffusers_main_requested()
        or not _diffusers_main_needs_dependency_pass()
        or _startup_repair_failed()
    ):
        return 1
    USE_UV = _bootstrap_uv()
    if not USE_UV:
        return 1
    for stale in Path(tempfile.gettempdir()).glob(f"{_PREFETCH_SCRATCH_PREFIX}*"):
        try:
            if time.time() - stale.stat().st_mtime > 3600:
                shutil.rmtree(stale, ignore_errors = True)
        except OSError:
            pass
    # Must match _diffusers_main_step's source to hit this cache entry.
    archive = None if release or _has_working_git() else _diffusers_main_archive(req)
    scratch = Path(tempfile.mkdtemp(prefix = _PREFETCH_SCRATCH_PREFIX))
    temp_reqs: list[Path] = []
    try:
        args = ("--target", str(scratch)) if release else ("--no-deps", "--target", str(scratch))
        if release:
            req = REQ_ROOT / "diffusers-pin.txt"
        if archive is not None:
            cmd = _build_uv_cmd((*args, f"diffusers @ {archive}"))
        else:
            actual_req, temp_reqs = _effective_requirements(req)
            # Same constraints as the install, or its resolve misses the cache.
            constraints = []
            if release and CONSTRAINTS.is_file():
                _constraints_file, _constraint_temps = _effective_constraints()
                temp_reqs.extend(_constraint_temps)
                constraints = ["-c", _uv_safe_path(_constraints_file)]
            cmd = _build_uv_cmd(args) + constraints + ["-r", _uv_safe_path(actual_req)]
        cmd, env = _pinned_cmd_and_env(cmd)
        result = subprocess.run(
            cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            env = env,
            **_windows_hidden_subprocess_kwargs(),
        )
    finally:
        for temp_req in temp_reqs:
            temp_req.unlink(missing_ok = True)
        shutil.rmtree(scratch, ignore_errors = True)
    if result.returncode != 0:
        if result.stdout:
            _safe_print(_redact_install_output(result.stdout))
        return 2
    return 0


HNSW_INSTALLER = SCRIPT_DIR / "install_hnsw_prebuilt.py"
_HNSW_OK = {"ready", "already", "disabled"}


def _hnsw_auto_install_disabled() -> bool:
    return os.environ.get("RAG_VEC_ANN_AUTO_INSTALL", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


def _hnsw_prefetch() -> bool:
    return os.environ.get("UNSLOTH_HNSW_PREFETCH", "").strip().lower() in {"1", "true", "yes", "on"}


def _hnsw_prebuilt_step() -> None:
    """11e. Optional HNSW pair; never fails the install (RAG falls back to exact search).

    On demand by default: the backend fetches it the first time a knowledge base is large enough
    to use it (core/rag/hnsw_runtime.py), so most installs never download it. UNSLOTH_HNSW_PREFETCH=1
    installs it now, e.g. on a machine that will be offline later."""
    if _hnsw_auto_install_disabled():
        _progress("HNSW search (disabled)")
        _record_step("hnsw-prebuilt", "disabled")
        return
    if not _hnsw_prefetch():
        _progress("HNSW search (on demand)")
        _record_step("hnsw-prebuilt", "on-demand")
        return
    _progress("HNSW search")
    try:
        spec = importlib.util.spec_from_file_location(
            "_unsloth_install_hnsw_prebuilt", HNSW_INSTALLER
        )
        module = importlib.util.module_from_spec(spec)
        # Register first: dataclasses resolve string annotations via sys.modules.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        result = module.ensure(sys.executable)
        status, detail = str(result.get("status")), str(result.get("detail") or "")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - an optional accelerator
        status, detail = "failed", f"{type(exc).__name__}: {exc}"
    _record_step("hnsw-prebuilt", status)
    if status not in _HNSW_OK:
        _note(
            f"HNSW search unavailable ({status}: {detail}); large knowledge bases use exact search"
        )


def _diffusers_main_step() -> None:
    if not _diffusers_main_active():
        _progress("diffusers main (none pinned, skipped)")
        _record_step("diffusers-main.txt", "skipped")
        return
    if not _diffusers_main_requested():
        _progress("diffusers main (opted out, skipped)")
        return
    if sys.version_info < DIFFUSERS_MAIN_MIN_PYTHON:
        _progress("diffusers main (skipped, needs python 3.11)")
        return
    req = REQ_ROOT / "diffusers-main.txt"
    if not req.is_file():
        _progress("diffusers main (skipped, no pin file)")
        return
    archive = None
    if not _has_working_git():
        archive = _diffusers_main_archive(req)
        if archive is None:
            _progress("diffusers main (skipped, no git)")
            _note(
                "No working git, so this install keeps the pinned Diffusers release instead of "
                "the pinned main build. Everything else works; models that need an unreleased "
                "Diffusers will refuse with a message naming the version they want.",
            )
            return
    # FULL_DEPS bypasses this: sizes miss same-size corruption.
    if not _full_deps_requested() and _diffusers_main_resident(req):
        _progress("diffusers main (satisfied, skipped)")
        _record_step("diffusers-main.txt", "skipped")
        return
    _progress("diffusers main (no git, from archive)" if archive else "diffusers main")
    _record_step("diffusers-main.txt", "ran")
    if archive is not None:
        installed = pip_install_try(
            "Installing the pinned Diffusers main build (zip archive, no git)",
            "--no-cache-dir",
            f"diffusers @ {archive}",
            constrain = False,
        )
    else:
        installed = pip_install_try(
            "Installing the pinned Diffusers main build",
            "--no-cache-dir",
            req = req,
            constrain = False,
        )
    if not installed:
        # "failed", not "skipped": stops the fast path forcing a doomed pass.
        _record_step("diffusers-main.txt", "failed")
        _note(
            "Could not install the pinned Diffusers main build, so this install keeps the pinned "
            "Diffusers release. Everything else works; models that need an unreleased Diffusers "
            f"will refuse with a message naming the version they want. Set {DIFFUSERS_MAIN_ENV}=0 "
            "to stop trying.",
        )


def _recorded_direct_url(dist_name: str) -> "dict | None":
    try:
        from importlib.metadata import distribution
        recorded = distribution(dist_name).read_text("direct_url.json")
    except Exception:  # noqa: BLE001 - absent metadata is a reason to install
        return None
    if not recorded:
        return None
    try:
        payload = json.loads(recorded)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _git_remote_commit(
    url: str,
    revision: str,
    timeout: int = 45,
) -> "str | None":
    """Peeled tags beat tag objects; branches beat same-name tags."""
    exe = shutil.which("git")
    if exe is None or not revision:
        return None
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("GIT_ASKPASS", "echo")
    try:
        probe = subprocess.run(
            # Pattern-filtered ls-remote omits the peeled line unless asked for it.
            [exe, "ls-remote", "--", url, revision, f"{revision}^{{}}"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
            env = env,
            **_windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if probe.returncode != 0:
        return None
    rows: dict[str, str] = {}
    for line in probe.stdout.splitlines():
        sha, _, ref = line.strip().partition("\t")
        if ref and _COMMIT_REVISION_RE.fullmatch(sha):
            rows[ref] = sha.lower()
    for ref in (
        f"refs/heads/{revision}",
        f"refs/tags/{revision}^{{}}",
        f"refs/tags/{revision}",
        revision,
    ):
        if ref in rows:
            return rows[ref]
    return next(iter(rows.values()), None) if len(rows) == 1 else None


def _uv_version() -> "str | None":
    if not USE_UV:
        return None
    try:
        probe = subprocess.run(
            ["uv", "--version"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 30,
            **_windows_hidden_subprocess_kwargs(),
        )
    except Exception:  # noqa: BLE001 - advisory
        return None
    return probe.stdout.strip() or None if probe.returncode == 0 else None


def _installer_python_tag() -> str:
    return "{}{}{}".format(
        sys.version_info.major,
        sys.version_info.minor,
        "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "",
    )


def _patch_metadata_is_pending() -> bool:
    try:
        sys.path.insert(0, str(SINGLE_ENV))
        try:
            import patch_metadata  # noqa: PLC0415
        finally:
            if sys.path and sys.path[0] == str(SINGLE_ENV):
                sys.path.pop(0)
        for name in patch_metadata.TARGETS:
            path = patch_metadata.metadata_path(name)
            if path is None:
                continue
            text = path.read_text(encoding = "utf-8")
            if any(pattern.search(text) for pattern, _replacement in patch_metadata.PATCHES):
                return True
    except Exception:  # noqa: BLE001 - unknown means run it, which is what it did before
        return True
    return False


def _run_patch_metadata() -> None:
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415

    try:
        sys.path.insert(0, str(SINGLE_ENV))
        try:
            import patch_metadata  # noqa: PLC0415
        finally:
            if sys.path and sys.path[0] == str(SINGLE_ENV):
                sys.path.pop(0)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            patch_metadata.main()
        if VERBOSE:
            for line in captured.getvalue().splitlines():
                if line.strip():
                    _note(line.strip())
        return
    except Exception:  # noqa: BLE001
        pass
    run(
        "Patching single-env metadata",
        [sys.executable, str(SINGLE_ENV / "patch_metadata.py")],
    )


# Digesting build outputs forced an offline rebuild.
_PLUGIN_BUILD_ARTIFACT_DIRS = frozenset({"__pycache__", "build", "dist", ".eggs"})


def _is_plugin_build_artifact(relative: Path) -> bool:
    parts = relative.parts
    if any(part in _PLUGIN_BUILD_ARTIFACT_DIRS for part in parts[:-1]):
        return True
    if any(part.endswith((".egg-info", ".dist-info")) for part in parts[:-1]):
        return True
    return parts[-1].endswith((".pyc", ".pyo"))


def _local_plugin_digest(plugin_dir: Path) -> "str | None":
    import hashlib

    if not plugin_dir.is_dir():
        return None
    digest = hashlib.sha256()
    try:
        paths = sorted(
            path
            for path in plugin_dir.rglob("*")
            if path.is_file() and not _is_plugin_build_artifact(path.relative_to(plugin_dir))
        )
        for path in paths:
            digest.update(
                path.relative_to(plugin_dir).as_posix().encode("utf-8", "surrogateescape")
            )
            digest.update(b"\x00")
            digest.update(path.read_bytes())
            digest.update(b"\x00")
    except OSError:
        return None
    return digest.hexdigest()


_DATA_RECIPES_PLUGINS = (LOCAL_DD_UNSTRUCTURED_PLUGIN, LOCAL_DD_GITHUB_PLUGIN)
_DATA_RECIPES_STEPS = (
    ("single-env/data-designer-deps.txt", "data designer deps"),
    ("single-env/data-designer.txt", "data designer"),
    ("plugins", "local plugin"),
)
_DATA_RECIPES_PREFETCH_ENV = "UNSLOTH_DATA_RECIPES_PREFETCH"


def _data_recipes_wanted() -> bool:
    if os.environ.get(_DATA_RECIPES_PREFETCH_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return bool(_installed_distribution_version("data-designer"))


def _data_recipes_steps() -> "tuple[bool, dict[str, str]]":
    deps_ran = not _skip_step(
        SINGLE_ENV / "data-designer-deps.txt", "data designer deps", no_deps = False
    )
    if deps_ran:
        pip_install(
            "Installing data-designer base dependencies",
            "--no-cache-dir",
            req = SINGLE_ENV / "data-designer-deps.txt",
        )

    dd_ran = not _skip_step(SINGLE_ENV / "data-designer.txt", "data designer", no_deps = True)
    if dd_ran:
        pip_install(
            "Installing data-designer",
            "--no-cache-dir",
            "--no-deps",
            req = SINGLE_ENV / "data-designer.txt",
        )

    # Digest, not version: a path-installed plugin's version never moves.
    digests: dict[str, str] = {}
    work: list[Path] = []
    recorded = (_PASS_EVIDENCE or {}).get("pass_inputs") or {}
    for plugin_dir in _DATA_RECIPES_PLUGINS:
        key = f"plugins/{plugin_dir.name}"
        digest = _local_plugin_digest(plugin_dir)
        if digest is not None:
            digests[key] = digest
        current = (
            _PASS_EVIDENCE is not None
            and digest is not None
            and recorded.get(key) == digest
            and bool(_installed_distribution_version(plugin_dir.name))
            and not _local_plugin_payload_is_damaged(plugin_dir.name)
        )
        if not current:
            work.append(plugin_dir)
    _progress("local plugin" if work else "local plugin (satisfied, skipped)")
    _record_step("plugins", "ran" if work else "skipped")
    for plugin_dir in work:
        pip_install(
            f"Installing local {plugin_dir.name} plugin",
            "--no-cache-dir",
            "--no-deps",
            str(plugin_dir),
            constrain = False,
        )
    return deps_ran or dd_ran, digests


_DATA_RECIPES_PROGRESS = "UNSLOTH_DATA_RECIPES|"


def _data_recipes_progress(phase: str, detail: str = "") -> None:
    _safe_print(f"{_DATA_RECIPES_PROGRESS}{phase}|{detail}", flush = True)


def _run_with_download_lines(cmd: "list[str]", **kwargs) -> "subprocess.CompletedProcess[bytes]":
    kept: list[bytes] = []
    with subprocess.Popen(cmd, **kwargs) as proc:
        for line in proc.stdout:
            kept.append(line)
            found = re.match(rb"\s*(Downloading|Downloaded) ([\w.-]+)", line)
            if found:
                _data_recipes_progress(found[1].decode().lower(), found[2].decode())
    return subprocess.CompletedProcess(cmd, proc.returncode, b"".join(kept))


def _site_dist_infos() -> "list[Path]":
    folders = {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}
    return [path for folder in folders if folder for path in Path(folder).glob("*.dist-info")]


def _drop_half_installed(before: "set[str]") -> None:
    for path in _site_dist_infos():
        name = path.name.split("-", 1)[0]
        if path.name not in before and (
            not (path / "METADATA").is_file() or install_manifest.damaged_payload_files(name, 1)
        ):
            shutil.rmtree(path, ignore_errors = True)


def _keep_what_is_installed() -> None:
    """uv override of installed versions (pip has none), or sqlfluff's old click breaks huggingface-hub."""
    lines = [
        f"{dist.metadata['Name']}=={dist.version}\n"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"] and dist.version
    ]
    folder = Path(tempfile.mkdtemp(prefix = "unsloth-data-recipes-"))
    atexit.register(shutil.rmtree, folder, ignore_errors = True)
    kept = folder / "installed.txt"
    kept.write_text("".join(sorted(set(lines))), encoding = "utf-8")
    os.environ["UV_OVERRIDE"] = " ".join(
        filter(None, (os.environ.get("UV_OVERRIDE"), _uv_safe_path(kept)))
    )


def _install_data_recipes() -> int:
    global USE_UV, _STEP, _TOTAL, _RUN_UV
    pending = install_manifest.data_recipes_pending_path()
    told = False
    while True:
        with install_manifest.pass_lock() as uncontended:
            if uncontended:
                if not install_manifest.data_recipes_missing():
                    return 0
                _data_recipes_progress("preparing")
                USE_UV = _bootstrap_uv()
                _STEP, _TOTAL = 0, len(_DATA_RECIPES_STEPS)
                try:
                    before = set(json.loads(pending.read_text(encoding = "utf-8")))
                    _drop_half_installed(before)
                    importlib.invalidate_caches()
                except (OSError, ValueError, TypeError):
                    names = sorted(path.name for path in _site_dist_infos())
                    pending.write_text(json.dumps(names), encoding = "utf-8")
                _keep_what_is_installed()
                _RUN_UV = _run_with_download_lines
                try:
                    _data_recipes_steps()
                    _run_patch_metadata()
                except SystemExit:
                    return 2
                finally:
                    _RUN_UV = None
                pending.unlink(missing_ok = True)
                return 0
        if not told:
            told = True
            _data_recipes_progress("waiting")
        time.sleep(1)


def _read_own_source() -> "bytes | None":
    try:
        return Path(__file__).read_bytes()
    except OSError:
        return None


# Read at start: core-packages can replace this file mid-run.
_INSTALLER_SOURCE_AT_START = _read_own_source()
_INSTALLER_RERUN_ENV = "UNSLOTH_INSTALLER_RERUN"
_LAST_PASS_ENV = "UNSLOTH_INSTALLER_LAST_PASS_MS"
_LAST_PASS_MS: "float | None" = None


class _InstallerReplaced(Exception):
    """The core-packages step replaced this file."""


def _installer_replaced() -> bool:
    if os.environ.get(_INSTALLER_RERUN_ENV) == "1" or _INSTALLER_SOURCE_AT_START is None:
        return False
    current = _read_own_source()
    return current is not None and current != _INSTALLER_SOURCE_AT_START


def _rerun_replaced_installer() -> int:
    """Call with the pass lock released. os.exec returns early on Windows."""
    _note("the update replaced this installer; finishing with the new version")
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    env = dict(os.environ)
    env[_INSTALLER_RERUN_ENV] = "1"
    env[_LAST_PASS_ENV] = str(_LAST_PASS_MS)
    if not IS_WINDOWS:
        kept_cpu = _RECORDED_TORCH_TAG == "cpu" and _RECORDED_TORCH_TAG_PINNED
        env[_RERUN_KEPT_CPU_ENV] = "1" if kept_cpu else ""
        env[_RERUN_XPU_TRIED_ENV] = str(_XPU_MOVE_TRIED or "")
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        env = env,
    ).returncode


def _specs_that_hold_torch(*wanted: str) -> "list[str]":
    """xformers 0.0.35 and newer need torch 2.10, so uv would swap an older torch that works."""
    if (
        not USE_UV
        or _TORCH_FREEZE_ACTIVE
        or _is_win_arm64_interpreter()
        or os.environ.get("UNSLOTH_TORCH_UPGRADE", "") == "1"
    ):
        return []
    held = _resident_torch_trio_pins()
    if not held or not held[0].startswith("torch=="):
        return []

    upgrade = [arg for name in ("unsloth", "unsloth-zoo") for arg in ("--upgrade-package", name)]

    def plan(*specs: str) -> "str | None":
        constraints, temps = _effective_constraints()
        limits = ["-c", _uv_safe_path(constraints)] if CONSTRAINTS.is_file() else []
        cmd, env = _pinned_cmd_and_env(
            _build_uv_cmd((*upgrade, *wanted, *specs, "--dry-run", "--color=never")) + limits
        )
        try:
            done = subprocess.run(
                cmd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, env = env, timeout = 300
            )
        except (OSError, subprocess.SubprocessError):
            return None
        finally:
            for temp in temps:
                temp.unlink(missing_ok = True)
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None

    def moves_torch(text: str) -> bool:
        return bool(re.search(r"^ *- torch(vision|audio)?==", text, re.M))

    planned = plan()
    if planned is None or not moves_torch(planned):
        return []
    ran, importable, *_ = _probe_torch_runtime()
    if ran and not importable:
        return []
    if (
        _cuda_torch_needs_dependency_pass()
        or _amd_torch_needs_dependency_pass()
        or _xpu_torch_needs_dependency_pass()
        or "+cpu" not in held[0]
        and (_explicit_cpu_torch_index_url() or _rocm_miscomputing_host())
    ):
        return []
    # Hold the unsloth versions the update picks, else uv may settle a conflict with an old release.
    for name in ("unsloth", "unsloth-zoo"):
        new = re.search(rf"^ *\+ {name}==(\S+)", planned, re.M)
        version = new[1] if new else _installed_distribution_version(name)
        if version:
            held.append(f"{name}=={version}")
    kept = plan(*held)
    if kept is None or moves_torch(kept):
        return []
    _note(f"keeping {held[0]}: the newest packages would have replaced it")
    return held


def _under_pass_lock(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        global _PASS_UNCONTENDED
        with install_manifest.pass_lock() as uncontended:
            _PASS_UNCONTENDED = uncontended
            return func(*args, **kwargs)

    return wrapper


@_under_pass_lock
def install_python_stack() -> int:
    global USE_UV, _STEP, _TOTAL, _PROGRESS_LINE_ACTIVE
    global _INSTALL_ACTIONS, _PASS_EVIDENCE, _CONSTRAINTS_CACHE, _CLOSURE_INDEX_CACHE
    global _BNB_ROCM_PASS_PROVENANCE, _LAST_PASS_MS
    _STEP = 0
    _INSTALL_ACTIONS = 0
    _PASS_EVIDENCE = None
    _CONSTRAINTS_CACHE = None
    _CLOSURE_INDEX_CACHE = None
    _BNB_ROCM_PASS_PROVENANCE = None
    _STEP_RESULTS.clear()
    _AUDITED_STEPS.clear()
    _PROGRESS_LINE_ACTIVE = False

    skip_base = os.environ.get("SKIP_STUDIO_BASE", "0") == "1"
    # --package installs a different package name (for testing).
    package_name = os.environ.get("STUDIO_PACKAGE_NAME", "unsloth")
    local_repo = os.environ.get("STUDIO_LOCAL_REPO", "")
    ci_source_overlay = os.environ.get("UNSLOTH_CI_SOURCE_OVERLAY", "")
    base_total = 14 if IS_WINDOWS else 15
    if IS_WINDOWS:
        base_total += 1
    if IS_MACOS or (NO_TORCH and not IS_WINDOWS):
        base_total -= 1
    if not IS_MACOS and not NO_TORCH:
        base_total += 1
        base_total += 1  # flash-attn, Linux and Windows
        if not IS_WINDOWS:
            base_total += 1
        else:
            base_total += 1
    if IS_MAC_ARM:
        base_total += 1  # MLX stack, same gate as the step itself
        # Re-resolve after the core phase may move unsloth-zoo; same gate, so the slot is always spent.
        base_total += 1  # MLX stack re-resolve
    if IS_MAC_ARM:
        base_total += 1  # MLX grammar engine (step 11d), same gate as the step itself
    base_total += 1
    if NO_TORCH and not skip_base:
        base_total += 1
    base_requirements = _shared_base_requirements() if skip_base else None
    _TOTAL = base_total - int(skip_base and base_requirements is None)

    # Read before the manifest is removed.
    _LAST_PASS_MS = _last_pass_end_ms()
    _PASS_EVIDENCE = _plan_pass(package_name, local_repo, ci_source_overlay)

    # Drop stale parked copy first; a missing manifest marks an interrupted run.
    _parked = install_manifest.previous_manifest_path()
    install_manifest.consume_previous_manifest()
    if install_manifest.manifest_is_present(_parked):
        _safe_print(
            f"error: could not remove the parked {install_manifest.PREVIOUS_MANIFEST_NAME} "
            f"in {install_manifest.venv_root()}; refusing to install behind evidence the "
            "next run would read as a completed pass",
            file = sys.stderr,
        )
        return 1
    if install_manifest.remove_manifest():
        install_manifest.consume_previous_manifest()
        if install_manifest.manifest_is_present(_parked):
            _safe_print(
                f"error: could not remove the parked {install_manifest.PREVIOUS_MANIFEST_NAME} "
                f"in {install_manifest.venv_root()}; refusing to install behind evidence the "
                "next run would read as a completed pass",
                file = sys.stderr,
            )
            return 1
    else:
        _safe_print(
            f"error: could not remove the stale {install_manifest.MANIFEST_NAME} in "
            f"{install_manifest.venv_root()}; refusing to install behind a marker "
            "that would still report this venv as complete",
            file = sys.stderr,
        )
        return 1

    # Marker survives a killed pass; without it the next update may delete the venv.
    install_manifest.set_no_torch_marker(NO_TORCH)
    _sync_rocm_torch_marker()

    USE_UV = _bootstrap_uv()

    if not _full_deps_requested() and _venv_pip_is_usable():
        _progress("pip bootstrap (satisfied, skipped)")
        _record_step("pip", "skipped")
    elif USE_UV:
        _progress("pip bootstrap")
        _record_step("pip", "ran")
        run(
            "Bootstrapping pip via uv",
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "pip",
            ],
        )
    else:
        _progress("pip bootstrap")
        _record_step("pip", "ran")
        _has_pip = (
            subprocess.run(
                [sys.executable, "-m", "pip", "--version"],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                **_windows_hidden_subprocess_kwargs(),
            ).returncode
            == 0
        )

        if not _has_pip:
            run(
                "Bootstrapping pip via ensurepip",
                [sys.executable, "-m", "ensurepip", "--upgrade"],
            )
        else:
            run(
                "Upgrading pip",
                [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            )

    _ensure_trust_floor()

    # Stale dist-info makes version() arbitrary; repair before any fast op.
    if not _repair_duplicate_core_metadata(
        (package_name, "unsloth-zoo"),
        local_repo = local_repo,
        ci_source_overlay = ci_source_overlay,
    ):
        return 1

    if not _repair_damaged_core_payload(_core_package_names(package_name), local_repo = local_repo):
        return 1

    # Runs despite skip_base or --no-torch; pins match utils/mlx_repair.py and unsloth-zoo.
    _mlx_specs_used: Optional[tuple[str, ...]] = None
    if IS_MAC_ARM:
        if _mlx_pins_are_installable():
            if (
                _may_skip_on_evidence()
                and _mlx_stack_is_current()
                and _inputs_unchanged(["single-env/overrides-darwin-arm64.txt"])
            ):
                _progress("MLX stack (satisfied, skipped)")
                _record_step("mlx", "skipped")
            else:
                _progress("MLX stack (Apple Silicon)")
                _record_step("mlx", "ran")
                pip_install(
                    "Installing MLX stack (mlx + mlx-lm + mlx-vlm)",
                    "--no-cache-dir",
                    *[arg for name in _MLX_NAMES for arg in ("--upgrade-package", name)],
                    *_mlx_specs_for_installed_zoo(),
                )
            if not NO_TORCH:
                _install_mlx_diffusion_engine()
            _mlx_specs_used = _mlx_specs_for_installed_zoo()
        else:
            _progress("MLX stack (skipped, no wheel for this macOS or Python)")
            _note(
                f"macOS {_macos_release_major() or 'unknown'} on Python "
                f"{sys.version_info.major}.{sys.version_info.minor} publishes no wheel for the "
                f"supported MLX versions (needs macOS {_MLX_MIN_MACOS_MAJOR}+ and Python "
                f"{_MLX_MIN_PYTHON[0]}.{_MLX_MIN_PYTHON[1]}+) -- leaving Train/Export disabled "
                "rather than failing the install"
            )

    # gfx906: note bnb presence before base install pulls a generic wheel.
    global _GFX906_BNB_ABSENT_BEFORE_BASE
    if not skip_base:
        _GFX906_BNB_ABSENT_BEFORE_BASE = not _bitsandbytes_installed()

    # 3. Core packages: unsloth-zoo + unsloth (or custom package name)
    released_core = not skip_base and not local_repo and package_name == "unsloth"
    newest_unsloth = _read_newest_unsloth() if released_core and USE_UV else None
    if skip_base:
        pass
    elif NO_TORCH:
        _progress("base packages (no torch)")
        unsloth_spec, zoo_spec = _desktop_unsloth_spec(package_name)
        pip_install(
            f"Updating {package_name} + unsloth-zoo (no-torch mode)",
            "--no-cache-dir",
            "--no-deps",
            "--upgrade-package",
            package_name,
            "--upgrade-package",
            "unsloth-zoo",
            unsloth_spec,
            zoo_spec,
        )
        pip_install(
            "Installing pydantic (with deps for compatible core)",
            "--no-cache-dir",
            "pydantic",
        )
        if not _skip_step(REQ_ROOT / "no-torch-runtime.txt", "no-torch runtime deps", no_deps = True):
            pip_install(
                "Installing no-torch runtime deps",
                "--no-cache-dir",
                "--no-deps",
                req = REQ_ROOT / "no-torch-runtime.txt",
            )
        if local_repo:
            _overlay_local_core_packages(local_repo)
    elif local_repo:
        _progress("base packages")
        with _FreezeNewTorchForCoreUpdate():
            pip_install(
                "Updating core packages",
                "--no-cache-dir",
                "--upgrade-package",
                "unsloth",
                "--upgrade-package",
                "unsloth-zoo",
                "unsloth",
                "unsloth-zoo",
                *_specs_that_hold_torch("unsloth", "unsloth-zoo"),
            )
        _overlay_local_core_packages(local_repo)
    elif package_name != "unsloth":
        _progress("base packages")
        pip_install(
            f"Installing {package_name}",
            "--no-cache-dir",
            package_name,
        )
    else:
        _progress("base packages")
        unsloth_spec, zoo_spec = _desktop_unsloth_spec(package_name)
        with _FreezeNewTorchForCoreUpdate():
            pip_install(
                "Updating core packages",
                "--no-cache-dir",
                "--upgrade-package",
                "unsloth",
                "--upgrade-package",
                "unsloth-zoo",
                unsloth_spec,
                zoo_spec,
                *_specs_that_hold_torch(unsloth_spec, zoo_spec),
            )

    _warn_if_unsloth_stayed_behind(newest_unsloth)
    # Raise to release the pass lock before the new installer runs.
    if _installer_replaced():
        raise _InstallerReplaced

    if IS_MAC_ARM:
        _mlx_specs_now = _mlx_specs_for_installed_zoo()
        if _mlx_specs_used is None or _mlx_specs_now == _mlx_specs_used:
            _progress("MLX stack (zoo unchanged, skipped)")
        else:
            _progress("MLX stack (re-resolved for the new zoo)")
            _record_step("mlx", "ran")
            pip_install(
                "Installing MLX stack for the upgraded unsloth-zoo",
                "--no-cache-dir",
                *[arg for name in _MLX_NAMES for arg in ("--upgrade-package", name)],
                *_mlx_specs_now,
            )

    if not skip_base:
        base_requirements = _shared_base_requirements()

    if base_requirements is not None:
        satisfied = _requirements_satisfied(base_requirements, no_deps = False)
        _record_step("base.txt", "skipped" if satisfied else "ran")
        if skip_base:
            _progress(
                "base requirements (satisfied, skipped)" if satisfied else "base requirements"
            )
        elif satisfied:
            _step(_LABEL, "shared base requirements are current")
        else:
            _step(_LABEL, "applying shared base requirements")
        if not satisfied:
            pip_install(
                "Applying shared base requirements",
                "--no-cache-dir",
                req = base_requirements,
            )

    if not IS_MACOS and not NO_TORCH:
        _progress(_torch_step_label("check"))
        # False means a required repair the mirror cannot express: abort.
        if _ensure_cuda_torch() is False:
            return 1
        if _ensure_rocm_torch() is False:
            return 1
        if _ensure_xpu_torch() is False:
            return 1
        if _ensure_cpu_torch() is False:
            return 1
        # The +xpu label drives this swap, so run after torch migrations.
        _ensure_xpu_triton()
        _restore_pypi_triton()

    if IS_WINDOWS and not NO_TORCH and not _has_usable_nvidia_gpu():
        _win_amd_gpu = False
        _hipinfo = _hip_sdk_hipinfo()
        if _hipinfo:
            try:
                _wr = subprocess.run(
                    [_hipinfo],
                    stdout = subprocess.PIPE,
                    stderr = subprocess.DEVNULL,
                    text = True,
                    encoding = "utf-8",
                    errors = "replace",
                    timeout = 10,
                )
                # Any exit code: hipinfo can crash after printing gcnArchName (#6043).
                _win_amd_gpu = "gcnarchname" in _wr.stdout.lower()
            except Exception:
                pass
        if _win_amd_gpu and not _rocm_windows_torch_installed:
            _note(
                "AMD GPU detected but ROCm PyTorch could not be auto-installed. "
                "Manual install may be required. See: "
                "https://unsloth.ai/docs/get-started/install/amd"
            )

    if not _skip_step(REQ_ROOT / "extras.txt", "unsloth extras", no_deps = False):
        pip_install(
            "Installing additional unsloth dependencies",
            "--no-cache-dir",
            *_sdist_only_build_args(*_extras_sdist_only_packages()),
            req = REQ_ROOT / "extras.txt",
        )

    if not _skip_step(REQ_ROOT / "extras-no-deps.txt", "extra codecs", no_deps = True):
        pip_install(
            "Installing extras (no-deps)",
            "--no-deps",
            "--no-cache-dir",
            *(_sdist_only_build_args("openai-whisper") if IS_WINDOWS else ()),
            req = REQ_ROOT / "extras-no-deps.txt",
        )

    if NO_TORCH:
        _progress("dependency overrides (skipped, no torch)")
    elif _rocm_windows_torch_installed or _installed_torch_is_windows_rocm():
        # Stock torchao dies on import here; only the export worker loads it.
        _progress("dependency overrides (Windows ROCm)")
        _install_torchao_for_torch(_probe_installed_torch_version(), default_index = True)
    else:
        _progress("dependency overrides")
        _install_torchao_for_torch(_probe_installed_torch_version())

    if not IS_WINDOWS and not IS_MACOS and not NO_TORCH:
        _triton_kernels_step()
        _ensure_user_c_compiler()

    if not IS_MACOS and not NO_TORCH:
        _progress("flash-attn")
        _ensure_flash_attn()
        _remove_stale_ssm_kernels()
        _ensure_int8_gemm()
        _ensure_triton_helper()

    if not _skip_step(REQ_ROOT / "studio.txt", "Unsloth Studio deps", no_deps = False):
        pip_install(
            "Installing Unsloth Studio dependencies",
            "--no-cache-dir",
            req = REQ_ROOT / "studio.txt",
        )

    _progress("anyio check")
    _repair_bad_anyio()

    # Deliberately outside skip_base: install.ps1 sets it and installs accelerate 1.15.
    if IS_WINDOWS:
        _progress("accelerate check")
        _repair_bad_accelerate()

    # After the pins above, whose versions work with the raised packages.
    _ensure_security_floors()

    _dd_ran, _plugin_digests = False, {}
    if _data_recipes_wanted():
        for _plugin_dir in _DATA_RECIPES_PLUGINS:
            if not _plugin_dir.is_dir():
                _note(f"❌ Missing local plugin directory: {_plugin_dir}", _red)
                return 1
        _dd_ran, _plugin_digests = _data_recipes_steps()
    else:
        for _dd_key, _dd_label in _DATA_RECIPES_STEPS:
            _progress(f"{_dd_label} (on first use)")
            _record_step(_dd_key, "on-demand")

    # Skip while 11c's main build is pinned and resident, or every update reinstalls both.
    if not _skip_step(
        REQ_ROOT / "diffusers-pin.txt",
        "diffusers pin",
        no_deps = False,
        superseded = _diffusers_main_supersedes_release(),
    ):
        pip_install(
            "Installing the pinned Diffusers release",
            "--no-cache-dir",
            req = REQ_ROOT / "diffusers-pin.txt",
        )

    _diffusers_main_step()

    # 11d. Apple Silicon grammar engine, outside skip_base (install.sh always skips base); failure only loses MLX response_format.
    if IS_MAC_ARM:
        if not _full_deps_requested() and _exact_distribution_spec_is_installed(_LLGUIDANCE_PIN):
            _progress("MLX grammar engine (satisfied, skipped)")
        else:
            _progress("MLX grammar engine")
            try:
                pip_install(
                    "Installing the MLX grammar engine (llguidance)",
                    "--no-cache-dir",
                    _LLGUIDANCE_PIN,
                )
            except SystemExit:
                _note(f"{_LLGUIDANCE_PIN} failed to install; MLX response_format stays unavailable")

    _hnsw_prebuilt_step()

    # 12. Patch metadata for single-env compatibility
    _finalize_ran = _dd_ran or _full_deps_requested() or _patch_metadata_is_pending()
    _progress("finalizing" if _finalize_ran else "finalizing (satisfied, skipped)")
    _record_step("patch-metadata", "ran" if _finalize_ran else "skipped")
    if _finalize_ran:
        _run_patch_metadata()

    torch_flavor_tag = ""
    if not IS_WINDOWS and not IS_MACOS and not NO_TORCH:
        _progress(_torch_step_label("final"))
        _torch_before_repair = str(_probe_installed_torch_version() or "")
        if _ensure_cuda_torch() is False:
            return 1
        if _ensure_rocm_torch() is False:
            return 1
        if _ensure_xpu_torch() is False:
            return 1
        if _ensure_cpu_torch() is False:
            return 1
        _ensure_xpu_triton()
        _torch_after_repair = str(_probe_installed_torch_version() or "")
        if _torch_after_repair and _torch_after_repair != _torch_before_repair:
            _note(
                f"torch moved from {_torch_before_repair or 'unknown'} to "
                f"{_torch_after_repair} during the repair -- re-selecting torchao and "
                "flash-attn"
            )
            _install_torchao_for_torch(_torch_after_repair)
            _ensure_flash_attn()
            _remove_stale_ssm_kernels()
        # Unguarded: torch==2.10.0 accepts a 2.10.0+rocm7.1 an earlier run may have left.
        _evict_xformers_built_for_another_torch(scope = "linux torch repair", family_only = True)
        _evict_xformers_requiring_another_torch()

    # 13w. Windows torch flavor invariant: last, after with-deps steps re-resolved torch.
    if IS_WINDOWS and not NO_TORCH:
        _progress(_torch_step_label("flavor"))
        torch_flavor_tag = _expected_torch_flavor_tag()
        _torch_before_flavor = str(_probe_installed_torch_version() or "")
        if not _ensure_expected_torch_flavor(torch_flavor_tag):
            return 1
        _torch_after_flavor = str(_probe_installed_torch_version() or "")
        if _torch_after_flavor and _torch_after_flavor != _torch_before_flavor:
            _ensure_flash_attn()
            _remove_stale_ssm_kernels()
        _ensure_xpu_triton()
    elif not NO_TORCH:
        torch_flavor_tag = _expected_torch_flavor_tag()

    _install_wheelhouse_optionals()

    _ensure_xformers_mslk()

    if not NO_TORCH:
        _ensure_datasets_tolerates_torchvision()

    # 13b. torchcodec is pinned to the torch minor, which markers cannot see.
    _codec_torch_ver = None
    _codec_hosted = None
    _codec_blocker = None
    if not NO_TORCH and (not PLATFORM_LACKS_TORCHCODEC_WHEEL or _wheelhouse_hosts("torchcodec")):
        _codec_blocker = _torchcodec_blocker()
        if not _codec_blocker:
            _codec_torch_ver = _probe_installed_torch_version() or _installed_distribution_version(
                "torch"
            )
    if not NO_TORCH and PLATFORM_LACKS_TORCHCODEC_WHEEL:
        _codec_hosted = _wheelhouse_torchcodec_version(_codec_torch_ver)
    if NO_TORCH:
        _progress("torchcodec (skipped, no torch)")
    elif _codec_blocker:
        _progress(f"torchcodec (skipped, {_codec_blocker})")
        if _installed_distribution_version("torchcodec") and _uninstall_distribution("torchcodec"):
            _note("removed torchcodec, which cannot load here -- soundfile and PyAV decode audio")
    elif _codec_hosted:
        _progress("torchcodec")
        if pip_install_try(
            f"Installing torchcodec=={_codec_hosted} from the Windows on ARM wheelhouse",
            "--no-deps",
            "--no-cache-dir",
            f"torchcodec=={_codec_hosted}",
            constrain = False,
        ):
            _note(f"windows on arm: installed torchcodec=={_codec_hosted} from the wheelhouse")
        else:
            _note(
                "windows on arm: could not install the wheelhouse torchcodec -- audio decoding stays disabled"
            )
    elif PLATFORM_LACKS_TORCHCODEC_WHEEL:
        _progress("torchcodec (skipped, no wheel for this platform)")
        if _wheelhouse_hosts("torchcodec"):
            _note(
                f"windows on arm: the wheelhouse torchcodec is outside the window torch "
                f"{_codec_torch_ver or 'unknown'} selects -- leaving audio decoding disabled"
            )
    elif not _codec_torch_ver:
        _progress("torchcodec (skipped, torch version unknown)")
        _note("could not read the installed torch version -- leaving torchcodec alone")
    elif _select_torchcodec_spec(_codec_torch_ver) is None:
        _progress("torchcodec (skipped, unsupported torch version)")
        _note(
            f"torch {_codec_torch_ver} is below the oldest supported torchcodec pairing "
            f"(torch 2.{_TORCHCODEC_MIN_KNOWN_MINOR}) -- leaving torchcodec alone"
        )
    elif not _torchcodec_spec_is_installable(_select_torchcodec_spec(_codec_torch_ver)):
        _progress("torchcodec (skipped, no wheel for this torch on this platform)")
        _note(
            f"torch {_codec_torch_ver} wants {_select_torchcodec_spec(_codec_torch_ver)}, "
            "which publishes no wheel here -- leaving audio decoding disabled"
        )
    else:
        _progress("torchcodec")
        _codec_spec = _select_torchcodec_spec(_codec_torch_ver)
        _codec_index = _torchcodec_index_url(_codec_torch_ver, _codec_spec)
        _codec_args = ("--no-deps", "--no-cache-dir")
        _codec_rebuild = False
        _codec_have = _installed_distribution_version("torchcodec") or ""
        _codec_want = None
        if _codec_index:
            _codec_args += ("--index-url", _codec_index)
            # An in-window build from another index satisfies pip, so check the local tag.
            _codec_want = _torchcodec_index_tag(_codec_torch_ver)
            if _codec_have and not _codec_build_is(_codec_want, _codec_have):
                _codec_args += ("--force-reinstall",)
                _codec_rebuild = True
        _codec_skip = (
            _may_skip_on_evidence()
            and not _codec_rebuild
            and _codec_spec_is_satisfied(_codec_spec, _codec_have)
        )
        _safe_print(
            f"   torch {_codec_torch_ver} detected -- "
            + (
                f"{_codec_spec} is already installed"
                if _codec_skip
                else f"installing {_codec_spec}"
            )
            + (f" from {_strip_index_url_credentials(_codec_index)}" if _codec_index else "")
            + (" (replacing a build from another index)" if _codec_rebuild else "")
        )
        if _codec_skip:
            _record_step("torchcodec", "skipped")
            _codec_ok = True
        else:
            _record_step("torchcodec", "ran")
            _codec_ok = pip_install_try("Installing torchcodec", *_codec_args, _codec_spec)
        if not _codec_ok and _codec_index and _STEP_RESULTS.get("torchcodec") == "ran":
            _note(
                f"{_strip_index_url_credentials(_codec_index)} did not serve {_codec_spec} "
                "-- retrying from the default index"
            )
            # Keep --force-reinstall, or pip keeps the wrong-accelerator wheel.
            _codec_retry_args = [
                a
                for i, a in enumerate(_codec_args)
                if a != "--index-url" and _codec_args[i - 1] != "--index-url"
            ]
            _codec_ok = pip_install_try("Installing torchcodec", *_codec_retry_args, _codec_spec)
        if not _codec_ok:
            _note(
                f"could not install {_codec_spec} -- audio decoding stays disabled, "
                "the rest of the install is unaffected"
            )

    # 14. Packages of older versions go; the final pip check is silent (third-party conflicts are expected).
    _remove_dropped_packages(_LAST_PASS_MS)
    _pip_check_ok = (_PASS_EVIDENCE or {}).get("pip_check_ok")
    if _INSTALL_ACTIONS > 0 or _pip_check_ok is not True:
        _pip_check_ok = (
            subprocess.run(
                [sys.executable, "-m", "pip", "check"],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                **_windows_hidden_subprocess_kwargs(),
            ).returncode
            == 0
        )

    if not _repair_duplicate_core_metadata(
        (package_name, "unsloth-zoo"),
        local_repo = local_repo,
        ci_source_overlay = ci_source_overlay,
    ):
        return 1

    if not _repair_damaged_core_payload(
        _core_package_names(package_name),
        local_repo = local_repo,
        require_present = True,
    ):
        return 1

    if not NO_TORCH and _explicit_torch_index_is_unusable() and not _resident_torch_flavor_tag():
        _safe_print(
            "   [WARN] could not verify the resident PyTorch flavor after declining the "
            "configured mirror; refusing to mark this update complete."
        )
        return 1

    if _smart_app_control_state():
        try:
            _use_known_launchers(Path(sys.prefix))
        except (Exception, SystemExit):  # noqa: BLE001 - pip and hf work through python -m
            pass

    # Written last, so an earlier kill leaves no success record.
    if (
        install_manifest.write_manifest(
            req_root = REQ_ROOT,
            steps_total = _TOTAL,
            package_name = package_name,
            no_torch = NO_TORCH,
            expected_torch_tag = _recordable_torch_flavor_tag(torch_flavor_tag),
            expected_torch_tag_pinned = bool(_recordable_torch_flavor_tag(torch_flavor_tag))
            and _expected_torch_flavor_was_pinned(_recordable_torch_flavor_tag(torch_flavor_tag)),
            woa_torch_index = os.environ.get("UNSLOTH_WOA_SELECTED_TORCH_INDEX"),
            # Digest the CURRENT REQ_ROOT: the core step may have replaced it.
            extra = {
                "pass_inputs": {
                    **install_manifest.pass_input_digests(REQ_ROOT),
                    **_plugin_digests,
                },
                "step_results": dict(_STEP_RESULTS),
                "known_unmet": _closure_record(),
                "known_unmet_index": _installed_index_digest(),
                "pip_check_ok": _pip_check_ok,
                "uv_version": _uv_version(),
                "installer_python_tag": _installer_python_tag(),
                **({_XPU_MOVE_TRIED_KEY: _XPU_MOVE_TRIED} if _XPU_MOVE_TRIED else {}),
            },
        )
        is None
    ):
        _safe_print(
            f"error: could not write {install_manifest.MANIFEST_NAME} to "
            f"{install_manifest.venv_root()}",
            file = sys.stderr,
        )
        return 1

    # After the manifest: the MLX probe can hang its full timeout.
    if IS_MAC_ARM:
        _report_mlx_stack_health(skipped = _STEP_RESULTS.get("mlx") == "skipped")

    _step(_LABEL, "installed")
    return 0


if __name__ == "__main__":
    # Probe children inherit this: a refused DLL fails the probe with no error box.
    turn_windows_loader_error_boxes_off()
    if sys.argv[1:] == ["--amd-torch-needs-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        _needs_pass = _amd_torch_needs_dependency_pass()
        _safe_print(
            f"{_AMD_FASTPATH_DECISION_MARKER}needs_pass={_needs_pass} no_torch={NO_TORCH} "
            f"is_linux={IS_LINUX} machine={platform.machine()!r} backend={_TORCH_BACKEND!r} "
            f"probe={_TORCH_RUNTIME_PROBE!r}"
        )
        sys.exit(0 if _needs_pass else 1)
    if sys.argv[1:] == ["--windows-rocm-device-packs-need-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        sys.exit(0 if _windows_rocm_device_packs_need_dependency_pass() else 1)
    if sys.argv[1:] == ["--cuda-torch-needs-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        sys.exit(0 if _cuda_torch_needs_dependency_pass() else 1)
    if sys.argv[1:] == ["--record-rocm-torch-request"]:
        _sync_rocm_torch_marker()
        sys.exit(0)
    if sys.argv[1:] == ["--xpu-torch-needs-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        sys.exit(0 if _xpu_torch_needs_dependency_pass() else 1)
    if sys.argv[1:] == ["--missing-torch-needs-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        sys.exit(0 if _missing_torch_needs_dependency_pass() else 1)
    if sys.argv[1:] == ["--repair-diffusers-main"]:
        sys.exit(_repair_diffusers_main())
    if sys.argv[1:] == ["--prefetch-diffusers-main"]:
        sys.exit(_prefetch_diffusers_main())
    if sys.argv[1:] == ["--diffusers-main-needs-dependency-pass"]:
        # Exit 0 forces the dependency pass; exit 1 keeps the fast path.
        sys.exit(0 if _diffusers_main_needs_dependency_pass() else 1)
    # The second name: a setup.ps1 from v0.1.943 to v0.1.945 still passes it.
    if sys.argv[1:] in (["--add-missing-wheels"], ["--add-missing-triton-helper"]):
        _add_missing_wheels()
        sys.exit(0)
    if sys.argv[1:] == ["--install-data-recipes"]:
        sys.exit(_install_data_recipes())
    if sys.argv[1:2] == ["--write-installer-constraints"] and len(sys.argv) == 3:
        _write_installer_constraints(sys.argv[2])
        sys.exit(0)
    if sys.argv[1:] == ["--retry-security-floors"]:
        _retry_security_floors()
        sys.exit(0)
    if any(_arg.startswith("-") for _arg in sys.argv[1:]):
        _safe_print(f"Unknown argument: {' '.join(sys.argv[1:])}")
        sys.exit(2)
    try:
        sys.exit(install_python_stack())
    except _InstallerReplaced:
        sys.exit(_rerun_replaced_installer())
