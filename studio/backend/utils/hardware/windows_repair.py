# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows: whether to repair an install onto the managed PyTorch. Torch-free, so /api/system may poll it."""

from __future__ import annotations

import functools
import os
import platform as _platform
import re
import sys
from typing import Callable, Optional

# Oldest torch supporting RTX 50-series.
WINDOWS_MANAGED_TORCH_FLOOR = (2, 13)
_SM120 = 12
# install.ps1 uses cu130 only with a CUDA 13.0 driver.
_MANAGED_ROUTE_DRIVER_CUDA = (13, 0)


def _dist_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001 -- not installed or unreadable
        return None


def _release(version: Optional[str]) -> Optional[tuple[int, ...]]:
    match = re.match(r"(\d+(?:\.\d+)*)", version or "")
    return tuple(int(p) for p in match.group(1).split(".")) if match else None


def _capabilities() -> dict:
    try:
        from utils.hardware.nvidia import get_compute_capabilities
        return get_compute_capabilities()
    except Exception:  # noqa: BLE001 -- unreadable counts as no card
        return {}


@functools.lru_cache(maxsize = 1)
def _driver_cuda_version() -> Optional[tuple[int, int]]:
    try:
        from utils.hardware import gpu_query
        from utils.hardware.nvidia import _nvidia_smi_executable
        from utils.native_path_leases import child_env_without_native_path_secret
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        result = gpu_query.run_nvidia_smi(
            [_nvidia_smi_executable()],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 5,
            env = child_env_without_native_path_secret(),
            **windows_hidden_subprocess_kwargs(),
        )
        match = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", result.stdout or "")
        return (int(match.group(1)), int(match.group(2))) if match else None
    except Exception:  # noqa: BLE001 -- unknown driver
        return None


def _repair_python_minor(environ = os.environ) -> str:
    """UNSLOTH_TORCH_UPGRADE=1 does not keep the existing venv's Python minor."""
    match = re.match(r"\s*(3\.\d+)", environ.get("UNSLOTH_PYTHON") or "")
    return match.group(1) if match else "3.13"


def _index_override_leaf(environ = os.environ) -> Optional[str]:
    url = (environ.get("UNSLOTH_TORCH_INDEX_URL") or "").strip()
    if url:
        return re.split(r"[?#]", url, maxsplit = 1)[0].rstrip("/").split("/")[-1].lower()
    family = (environ.get("UNSLOTH_TORCH_INDEX_FAMILY") or "").strip().strip("/")
    return family.split("/")[-1].lower() if family else None


_UV_TRUE = ("1", "t", "true", "y", "yes", "on")
# Mirrors install.ps1 Test-MirrorConfigured -Tool uv.
_UV_INDEX_LINE = re.compile(
    r"^\s*(\[\[(tool\.uv\.)?index\]\]|(pip\.)?(index|index-url|default-index|extra-index-url|no-index)\s*=)",
    re.M,
)


def _uv_config_files(environ) -> list[str]:
    """Must match install.ps1 Test-MirrorConfigured's uv config files and precedence."""
    home = environ.get("USERPROFILE")
    installer_cwd = os.path.join(home, ".unsloth") if home else None
    work_dir = environ.get("UV_WORKING_DIR") or environ.get("UV_WORKING_DIRECTORY")
    base = os.path.abspath(os.path.join(installer_cwd or os.getcwd(), work_dir or ""))
    if environ.get("UV_CONFIG_FILE"):
        return [os.path.abspath(os.path.join(base, environ["UV_CONFIG_FILE"]))]
    if str(environ.get("UV_NO_CONFIG", "")).strip().lower() in _UV_TRUE:
        return []
    files = []
    if environ.get("APPDATA"):
        files.append(os.path.join(environ["APPDATA"], "uv", "uv.toml"))
    if (
        environ.get("ProgramData")
        and str(environ.get("UV_NO_SYSTEM_CONFIG", "")).strip().lower() not in _UV_TRUE
    ):
        files.append(os.path.join(environ["ProgramData"], "uv", "uv.toml"))
    if installer_cwd or work_dir or environ.get("UV_PROJECT"):
        directory = os.path.abspath(os.path.join(base, environ.get("UV_PROJECT") or ""))
        while directory:
            if os.path.isfile(os.path.join(directory, "uv.toml")):
                files.append(os.path.join(directory, "uv.toml"))
                break
            pyproject = os.path.join(directory, "pyproject.toml")
            try:
                with open(pyproject, encoding = "utf-8", errors = "replace") as handle:
                    if re.search(r"^\s*\[+tool\.uv(\.|\])", handle.read(), re.M):
                        files.append(pyproject)
                        break
            except OSError:
                pass
            parent = os.path.dirname(directory)
            directory = parent if parent != directory else ""
    return files


def _installer_admits_managed_torch(environ = os.environ) -> bool:
    """Mirrors install.ps1's Test-PypiUnslothAdmitsTorch gates."""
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
    """Mirrors install.ps1's Test-Cu130Torch213Platform."""
    leaf = _index_override_leaf(environ)
    return (
        _platform.machine().lower() in ("amd64", "x86_64")
        and _repair_python_minor(environ) == "3.13"
        and leaf in (None, "cu130")
        and _installer_admits_managed_torch(environ)
    )


def windows_repair_recommendation(
    platform: str = sys.platform,
    dist_version: Callable[[str], Optional[str]] = _dist_version,
    capabilities: Callable[[], dict] = _capabilities,
    managed_route_host: Callable[[], bool] = _managed_route_host,
    driver_cuda_version: Callable[[], Optional[tuple[int, int]]] = _driver_cuda_version,
) -> Optional[dict]:
    """xFormers is never a reason to repair: managed 0.0.35 cu130 cutlass kernels stop at sm_90."""
    if platform != "win32":
        return None
    torch_version = dist_version("torch")
    # A CPU wheel is a different repair.
    if not torch_version or "+cu" not in torch_version:
        return None
    if not any(int(cap[0]) >= _SM120 for cap in capabilities().values()):
        return None
    torch_release = _release(torch_version)
    if torch_release is None or torch_release[:2] >= WINDOWS_MANAGED_TORCH_FLOOR:
        return None
    reason = "torch_older_than_managed"
    if not managed_route_host():
        return None
    driver = driver_cuda_version()
    if driver is not None and driver < _MANAGED_ROUTE_DRIVER_CUDA:
        reason = "driver_older_than_managed"
    return {
        "reason": reason,
        "torch": torch_version,
        "managed_torch": ".".join(map(str, WINDOWS_MANAGED_TORCH_FLOOR)),
    }
