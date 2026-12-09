# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import platform as _platform
import re
import sys
import sysconfig
from typing import Callable, Optional

from utils.hardware.windows_repair import _UV_INDEX_LINE, _UV_TRUE, _dist_version, _release

# First torch with the fused MPS (prefill) attention kernel; diffusion_attention.mps_prefill_supported agrees.
MAC_FUSED_ATTENTION_TORCH = (2, 13)
# install.sh's managed macOS torch lower bound ($_MACOS_NEW_INSTALL_TORCH).
MAC_MANAGED_TORCH = "2.14.1"
# install.sh's _macos_torch213_host_ok: torch 2.13+ ships macosx_14_0 wheels only.
_MIN_MACOS_MAJOR = 14
_ROUTE_PYTHON_MINORS = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))


def _mps_device() -> bool:
    """Whether torch runs on MPS; an unimported torch counts as MPS, since arm64 wheels always build it."""
    torch = sys.modules.get("torch")
    if torch is None:
        return True
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        return False


def _macos_major() -> Optional[int]:
    match = re.match(r"(\d+)", _platform.mac_ver()[0] or "")
    return int(match.group(1)) if match else None


def _uv_config_files(environ) -> list[str]:
    """The uv config files install.sh's _mirror_configured reads; the project walk starts at ~/.unsloth."""
    home = environ.get("HOME") or ""
    files = []
    if environ.get("UV_CONFIG_FILE"):
        files.append(environ["UV_CONFIG_FILE"])
    if home:
        directory = os.path.join(home, ".unsloth")
        while directory:
            if os.path.isfile(os.path.join(directory, "uv.toml")):
                files.append(os.path.join(directory, "uv.toml"))
                break
            try:
                with open(
                    os.path.join(directory, "pyproject.toml"), encoding = "utf-8", errors = "replace"
                ) as handle:
                    if re.search(r"^\s*\[+tool\.uv(\.|\])", handle.read(), re.M):
                        files.append(os.path.join(directory, "pyproject.toml"))
                        break
            except OSError:
                pass
            parent = os.path.dirname(directory)
            directory = parent if parent != directory else ""
    xdg_home = environ.get("XDG_CONFIG_HOME") or (os.path.join(home, ".config") if home else "")
    if xdg_home:
        files.append(os.path.join(xdg_home, "uv", "uv.toml"))
    files += ["/etc/xdg/uv/uv.toml", "/etc/uv/uv.toml"]
    files += [
        os.path.join(d, "uv", "uv.toml")
        for d in (environ.get("XDG_CONFIG_DIRS") or "").split(":")
        if d
    ]
    return files


def _installer_admits_managed_torch(environ = os.environ) -> bool:
    if str(environ.get("UV_OFFLINE", "")).strip().lower() in _UV_TRUE:
        return False
    if environ.get("UV_EXCLUDE_NEWER") or environ.get("UV_EXCLUDE_NEWER_PACKAGE"):
        return False
    if any(
        environ.get(name)
        for name in ("UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_INDEX", "UV_EXTRA_INDEX_URL")
    ):
        return False
    for path in _uv_config_files(environ):
        try:
            with open(path, encoding = "utf-8", errors = "replace") as handle:
                if _UV_INDEX_LINE.search(handle.read()):
                    return False
        except OSError:
            continue
    return True


def _managed_route_host(environ = os.environ) -> bool:
    major = _macos_major()
    return (
        _platform.machine() == "arm64"
        and major is not None
        and major >= _MIN_MACOS_MAJOR
        and tuple(sys.version_info[:2]) in _ROUTE_PYTHON_MINORS
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
        and not (environ.get("UNSLOTH_TORCH_INDEX_URL") or "").strip()
        and not (environ.get("UNSLOTH_TORCH_INDEX_FAMILY") or "").strip()
        and _installer_admits_managed_torch(environ)
    )


def mac_repair_recommendation(
    platform: str = sys.platform,
    machine: Callable[[], str] = _platform.machine,
    dist_version: Callable[[str], Optional[str]] = _dist_version,
    mps_device: Callable[[], bool] = _mps_device,
    managed_route_host: Callable[[], bool] = _managed_route_host,
) -> Optional[dict]:
    """Hint for an MPS torch without the fused attention kernel that Repair can upgrade; else None."""
    if platform != "darwin" or machine() != "arm64":
        return None
    torch_version = dist_version("torch")
    if not torch_version:
        return None  # Chat only (--no-torch): MLX serves it; attention speed is moot
    torch_release = _release(torch_version)
    if torch_release is None or torch_release[:2] >= MAC_FUSED_ATTENTION_TORCH:
        return None
    if not mps_device() or not managed_route_host():
        return None
    return {
        "reason": "mps_torch_older_than_managed",
        "torch": torch_version,
        "managed_torch": MAC_MANAGED_TORCH,
    }
