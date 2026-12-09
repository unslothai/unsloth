# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple Silicon: whether an existing install should be repaired onto the managed PyTorch.

An existing home keeps the torch it was installed with (2.10 on older homes); only a repair
(UNSLOTH_TORCH_UPGRADE=1) moves it to install.sh's managed macOS build, torch 2.14.1. torch 2.13 is the
first with a fused MPS attention kernel: older builds run image and video attention on the MPSGraph
math path, several times slower. A hint only: nothing here starts an upgrade.
Torch-free: package metadata and platform reads, so the polled /api/system may call it."""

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
# Lower bound of install.sh's managed macOS torch for new installs and repairs ($_MACOS_NEW_INSTALL_TORCH).
MAC_MANAGED_TORCH = "2.14.1"
# install.sh's _macos_torch213_host_ok: torch 2.13+ ships macosx_14_0 wheels only.
_MIN_MACOS_MAJOR = 14
# install.sh's _macos_torch213_platform: the venv minors 2.13+ has macOS wheels for.
_ROUTE_PYTHON_MINORS = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))


def _mps_device() -> bool:
    """Whether torch runs on MPS here, without importing torch: an imported torch answers itself; otherwise the
    macOS arm64 wheels always build MPS, and the route below already needs macOS 14."""
    torch = sys.modules.get("torch")
    if torch is None:
        return True
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001 -- unreadable counts as no MPS
        return False


def _macos_major() -> Optional[int]:
    match = re.match(r"(\d+)", _platform.mac_ver()[0] or "")
    return int(match.group(1)) if match else None


def _uv_config_files(environ) -> list[str]:
    """install.sh's _mirror_configured uv list: UV_CONFIG_FILE, the project config found walking up from the
    installer's directory (Desktop runs install.sh from ~/.unsloth), the user file, /etc/xdg and /etc, then
    every XDG_CONFIG_DIRS entry."""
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
    """install.sh's _pypi_unsloth_admits_torch gates before its PyPI read: offline, an exclude-newer cutoff, or a
    configured package mirror (env or uv config file) keeps the resident torch, so Repair cannot reach 2.14."""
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
    """install.sh's macOS 2.14 route: arm64, macOS 14+, a GIL-enabled venv Python 3.10-3.14, no torch index
    override (UNSLOTH_TORCH_INDEX_URL / _FAMILY pin the index), and a package source that admits 2.14."""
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
    """``{"reason": "mps_torch_older_than_managed", "torch", "managed_torch"}`` when this Apple Silicon MPS install
    has a torch without the fused MPS attention kernel and Repair can reach the managed one; else None."""
    if platform != "darwin" or machine() != "arm64":
        return None
    torch_version = dist_version("torch")
    if not torch_version:
        return (
            None  # Chat only (--no-torch): MLX serves it, and attention speed is not the question
        )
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
