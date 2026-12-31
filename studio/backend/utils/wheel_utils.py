# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import http.client
import importlib.metadata
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from utils.code_integrity import smart_app_control_is_on
from utils.native_path_leases import child_env_without_native_path_secret
from utils.child_stdio import utf8_child_env
from utils.subprocess_compat import windows_hidden_subprocess_kwargs

_logger = logging.getLogger(__name__)

FLASH_ATTN_RELEASE_BASE_URL = "https://github.com/Dao-AILab/flash-attention/releases/download"
CAUSAL_CONV1D_PACKAGE_VERSION = "1.6.1"
CAUSAL_CONV1D_RELEASE_TAG = "v1.6.1.post4"
CAUSAL_CONV1D_RELEASE_BASE_URL = "https://github.com/Dao-AILab/causal-conv1d/releases/download"
MAMBA_SSM_PACKAGE_VERSION = "2.3.1"
MAMBA_SSM_RELEASE_TAG = "v2.3.1"
MAMBA_SSM_RELEASE_BASE_URL = "https://github.com/state-spaces/mamba/releases/download"


# No arch gate, deliberately (#5420, #6961); the post-install import check catches bad wheels.
def wheel_platform_tag() -> str | None:
    machine = platform.machine().lower()
    if sys.platform.startswith("linux"):
        if machine in {"x86_64", "amd64"}:
            return "linux_x86_64"
        if machine in {"aarch64", "arm64"}:
            return "linux_aarch64"
    elif sys.platform == "win32":
        if machine in {"x86_64", "amd64"}:
            return "win_amd64"
        if machine in {"arm64", "aarch64"}:
            return "win_arm64"
    return None


def _loaded_torch_wheel_env() -> dict[str, str] | None:
    """Keep in step with the probe child's fields."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        import re
        import sysconfig

        parts = torch.__version__.split("+", 1)[0].split(".")[:2]
        minor = re.sub(r"[^0-9].*", "", parts[1]) if len(parts) > 1 else "0"
        cuda = torch.version.cuda
        hip = getattr(torch.version, "hip", None)
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        return {
            "python_tag": py_tag,
            "abi_tag": py_tag + ("t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""),
            "torch_mm": parts[0] + "." + minor,
            "torch_version": str(torch.__version__),
            "cuda_version": str(cuda) if cuda else "",
            "cuda_major": str(int(str(cuda).split(".", 1)[0])) if cuda else "",
            "hip_version": str(hip) if hip else "",
            "cxx11abi": str(torch._C._GLIBCXX_USE_CXX11_ABI).upper(),
        }
    except Exception:
        return None


def probe_torch_wheel_env(
    *,
    timeout: int | None = None,
    include_windows: bool = False,
    reuse_loaded_torch: bool = False,
) -> dict[str, str] | None:
    platform_tag = wheel_platform_tag()
    if platform_tag is None:
        return None
    if platform_tag.startswith("win_") and not include_windows:
        return None
    if reuse_loaded_torch:
        env = _loaded_torch_wheel_env()
        if env is not None:
            env["platform_tag"] = platform_tag
            return env

    try:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, sys, sysconfig, re, torch; "
                    "parts = torch.__version__.split('+', 1)[0].split('.')[:2]; "
                    "minor = re.sub(r'[^0-9].*', '', parts[1]) if len(parts) > 1 else '0'; "
                    "torch_mm = parts[0] + '.' + minor; "
                    "print(json.dumps({"
                    "'python_tag': f'cp{sys.version_info.major}{sys.version_info.minor}', "
                    "'abi_tag': f'cp{sys.version_info.major}{sys.version_info.minor}' + ('t' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''), "
                    "'torch_mm': torch_mm, "
                    # xFormers wheels need the full torch release and CUDA version, not just major/minor.
                    "'torch_version': str(torch.__version__), "
                    "'cuda_version': str(torch.version.cuda) if torch.version.cuda else '', "
                    "'cuda_major': str(int(str(torch.version.cuda).split('.', 1)[0])) if torch.version.cuda else '', "
                    "'hip_version': str(torch.version.hip) if getattr(torch.version, 'hip', None) else '', "
                    "'cxx11abi': str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()"
                    "}))"
                ),
            ],
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
            env = utf8_child_env(child_env_without_native_path_secret()),
            **windows_hidden_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return None

    if probe.returncode != 0:
        return None

    try:
        env = json.loads(probe.stdout.strip())
    except json.JSONDecodeError:
        return None
    env["platform_tag"] = platform_tag
    return env


# torch 2.11/2.12 reuse 2.10 wheels; measure new keys, as ABI breaks cause undefined symbol errors.
_PREBUILT_WHEEL_TORCH_MM = {"2.11": "2.10", "2.12": "2.10"}


def prebuilt_wheel_torch_mm(torch_mm: str) -> str:
    return _PREBUILT_WHEEL_TORCH_MM.get(torch_mm, torch_mm)


# torch 2.13+ broke the extension ABI, so prebuilt-cuda-wheels.yml builds these.
UNSLOTH_PREBUILT_RELEASE_BASE_URL = "https://github.com/unslothai/unsloth/releases/download"
UNSLOTH_PREBUILT_RELEASE_TAG = "prebuilt-wheels-cu13"

# Extension-free mamba_ssm: its causal conv needs unsloth_zoo's Triton drop-ins.
MAMBA_SSM_PURE_VERSION = "2.3.2.post1"
MAMBA_SSM_PURE_WHEEL = f"mamba_ssm-{MAMBA_SSM_PURE_VERSION}-py3-none-any.whl"


# studio/native_kernels/int8_gemm: static cudart, so one wheel per platform fits every torch and CUDA 12/13.
I8GEMM_DISTRIBUTION = "unsloth-studio-i8gemm"
I8GEMM_VERSION = "1.0.2"
_I8GEMM_PLATFORMS = {"linux_x86_64": "manylinux_2_28_x86_64", "win_amd64": "win_amd64"}


def int8_gemm_platform_supported() -> bool:
    return wheel_platform_tag() in _I8GEMM_PLATFORMS


def int8_gemm_wheel_url(env: dict[str, str] | None) -> str | None:
    if env is None or env.get("hip_version") or not env.get("cuda_major"):
        return None
    platform = _I8GEMM_PLATFORMS.get(str(env.get("platform_tag") or ""))
    if platform is None:
        return None
    return (
        f"{UNSLOTH_PREBUILT_RELEASE_BASE_URL}/{UNSLOTH_PREBUILT_RELEASE_TAG}/"
        f"unsloth_studio_i8gemm-{I8GEMM_VERSION}-py3-none-{platform}.whl"
    )


TRITON_HELPER_DISTRIBUTION = "unsloth-triton-helper"
TRITON_HELPER_VERSION = "1.0.0"


def triton_helper_wheel_url() -> str | None:
    platform = wheel_platform_tag()
    if platform not in ("win_amd64", "win_arm64"):
        return None
    return (
        f"{UNSLOTH_PREBUILT_RELEASE_BASE_URL}/{UNSLOTH_PREBUILT_RELEASE_TAG}/"
        f"unsloth_triton_helper-{TRITON_HELPER_VERSION}-py3-none-{platform}.whl"
    )


def mamba_ssm_pure_wheel_url(env: dict[str, str] | None = None) -> str:
    return (
        f"{UNSLOTH_PREBUILT_RELEASE_BASE_URL}/{UNSLOTH_PREBUILT_RELEASE_TAG}/{MAMBA_SSM_PURE_WHEEL}"
    )


# Exact torch minors, not a floor; add one only after the workflow builds and smoke-tests it.
_UNSLOTH_PREBUILT_TORCH_MM = frozenset({"2.13", "2.14"})

# Reuse only where measured on a GPU; measure a platform before adding its row.
_UNSLOTH_PREBUILT_REUSED_TORCH_MM: dict[tuple[str, str], str] = {
    ("linux_x86_64", "2.15"): "2.14",
    ("linux_x86_64", "2.16"): "2.14",
    ("win_amd64", "2.15"): "2.14",
    ("win_amd64", "2.16"): "2.14",
    ("linux_aarch64", "2.15"): "2.14",
    ("linux_aarch64", "2.16"): "2.14",
}

_UNSLOTH_PREBUILT_VERSIONS = {
    "flash_attn": "2.8.4",
    "causal_conv1d": "1.7.0",
    "mamba_ssm": "2.3.2.post1",
}

# platform_tag -> (cxx11abi, published interpreters); list only wheels on the release.
_UNSLOTH_PREBUILT_PLATFORMS: dict[str, tuple[str, frozenset[str] | None]] = {
    "linux_x86_64": ("TRUE", frozenset({"cp313"})),
    "win_amd64": ("TRUE", frozenset({"cp313"})),
    "linux_aarch64": ("TRUE", frozenset({"cp313"})),
    "win_arm64": ("TRUE", frozenset({"cp313"})),
}

_UNSLOTH_PREBUILT_EXTRA_CELLS: dict[tuple[str, str], frozenset[str]] = {
    ("win_amd64", "2.10"): frozenset({"cp311", "cp312", "cp313"}),
    ("win_amd64", "2.11"): frozenset({"cp311", "cp312", "cp313"}),
    ("win_amd64", "2.12"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_x86_64", "2.10"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_x86_64", "2.11"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_x86_64", "2.12"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_aarch64", "2.10"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_aarch64", "2.11"): frozenset({"cp311", "cp312", "cp313"}),
    ("linux_aarch64", "2.12"): frozenset({"cp311", "cp312", "cp313"}),
}

# Linux torch 2.10-2.12: only these two are our builds; flash-attn comes from upstream, whose wheel is smaller.
_UNSLOTH_PREBUILT_EXTRA_CELL_PREFIXES: dict[str, frozenset[str]] = {
    "linux_x86_64": frozenset({"causal_conv1d", "mamba_ssm"}),
    "linux_aarch64": frozenset({"causal_conv1d", "mamba_ssm"}),
}

_WIN_ARM64_FLASH_PYTHONS = frozenset({"cp311", "cp312", "cp313", "cp314"})
_UNSLOTH_WIN_ARM64_CELLS: dict[str, dict[str, frozenset[str]]] = {
    "flash_attn": {"2.14": _WIN_ARM64_FLASH_PYTHONS, "2.15": _WIN_ARM64_FLASH_PYTHONS},
    "causal_conv1d": {"2.14": frozenset({"cp313"})},
    "mamba_ssm": {"2.14": frozenset({"cp313"})},
}
_WIN_ARM64_MIN_CUDA = (13, 4)


def _cuda_at_least(env: dict[str, str], floor: tuple[int, int]) -> bool:
    try:
        major, minor = (int(part) for part in str(env.get("cuda_version") or "").split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= floor


NVIDIA_WOA_FLASH_ATTN_RELEASE_URL = (
    "https://github.com/NVIDIA/pytorch-windows-ci/releases/download/Flash-Attention-for-WoA"
)
NVIDIA_WOA_FLASH_ATTN_VERSION = "2.8.4"
NVIDIA_WOA_FLASH_ATTN_TORCH_MM = "2.14"
NVIDIA_WOA_FLASH_ATTN_SHA256 = {
    "cp311": "1995cf916142eeadf8474ec992b2215d3b0319dfbf0b2b57b627f1c3d2f907e4",
    "cp312": "4be12d62df9e5adafc1be7451b9b3b2ea335d43ebd1b8288e642097144236de2",
    "cp313": "54d1c98df04b133d227d5414a9d6d9d668e4b049246b96ecfd811b8272a9d926",
    "cp314": "b016989f1d30a01edc9fff9ba5643170174c27cc12968fdaa33ca1c055eb17aa",
    "cp314t": "c5269dc146c61a35e95df34aea81f35b85d7449d912325e4af00640f63cfcd5a",
}
# torch minor -> (release URL, abi tag -> sha256); wheels work only on that exact minor.
NVIDIA_WOA_FLASH_ATTN_RELEASES: dict[str, tuple[str, dict[str, str]]] = {
    NVIDIA_WOA_FLASH_ATTN_TORCH_MM: (
        NVIDIA_WOA_FLASH_ATTN_RELEASE_URL,
        NVIDIA_WOA_FLASH_ATTN_SHA256,
    ),
    "2.15": (
        f"{NVIDIA_WOA_FLASH_ATTN_RELEASE_URL}-torch2.15",
        {
            "cp311": "aea522334852454885af363360da7a38471a29c229ef14dd1dae2e27faa87fed",
            "cp312": "52d7c6d05b6857384336a1356504f34ec7022ec51dffaa822f09b4564fbc35f4",
            "cp313": "a108a9f39c622d21d35a4d94ec7c3095d89718bda7878616ec31534d00e826eb",
            "cp314": "51b34de575067b1fe6044cb924a37ff9c4e05ce60a3fb88914ad4cb2ad1fb7b8",
            "cp314t": "f78dfbbe84e7016da1028480f4b216ec58c274f80f00639e91e2ce78d538cad7",
            "cp315": "90b90880e663289ef935cc1bd959578d18607c9214947a818be0ba82cc706314",
            "cp315t": "37794b35f1c32edf5c5e074b2391fc678f433390589b5efc4761426a137d7d02",
        },
    ),
}


def is_windows_wheel_env(env: dict[str, str] | None) -> bool:
    return bool(env) and str(env.get("platform_tag") or "").startswith("win_")


def nvidia_woa_flash_attn_wheel_url(env: dict[str, str] | None) -> str | None:
    if env is None or env.get("platform_tag") != "win_arm64":
        return None
    torch_mm = str(env.get("torch_mm") or "")
    release = NVIDIA_WOA_FLASH_ATTN_RELEASES.get(torch_mm)
    if release is None or not _cuda_at_least(env, _WIN_ARM64_MIN_CUDA):
        return None
    release_url, digests = release
    python_tag = env.get("python_tag") or ""
    abi_tag = env.get("abi_tag") or python_tag
    digest = digests.get(abi_tag)
    if not python_tag or digest is None or not abi_tag.startswith(python_tag):
        return None
    filename = (
        f"flash_attn-{NVIDIA_WOA_FLASH_ATTN_VERSION}+cu13torch{torch_mm}"
        f"-{python_tag}-{abi_tag}-win_arm64.whl"
    )
    return f"{release_url}/{filename}#sha256={digest}"


def is_nvidia_woa_flash_attn(version: str | None) -> bool:
    # NVIDIA's metadata version carries +cu13torchX.Y; ours is the plain version.
    return bool(
        wheel_platform_tag() == "win_arm64"
        and re.fullmatch(r"[0-9.]+\+cu13torch[0-9.]+", str(version or ""))
    )


def unsloth_prebuilt_wheel_url(*, filename_prefix: str, env: dict[str, str] | None) -> str | None:
    """None leaves resolution unchanged; answer only for published cells, as a wrong URL 404s."""
    if env is None:
        return None
    platform_tag = str(env.get("platform_tag") or "")
    torch_mm = str(env.get("torch_mm"))
    asset_torch_mm = _UNSLOTH_PREBUILT_REUSED_TORCH_MM.get((platform_tag, torch_mm), torch_mm)
    if platform_tag == "win_arm64":
        extra_pythons = _UNSLOTH_WIN_ARM64_CELLS.get(filename_prefix, {}).get(torch_mm)
        if extra_pythons is None or not _cuda_at_least(env, _WIN_ARM64_MIN_CUDA):
            return None
    else:
        extra_pythons = _UNSLOTH_PREBUILT_EXTRA_CELLS.get((platform_tag, asset_torch_mm))
    if asset_torch_mm not in _UNSLOTH_PREBUILT_TORCH_MM and extra_pythons is None:
        return None
    if env.get("cuda_major") != "13":
        return None
    platform_spec = _UNSLOTH_PREBUILT_PLATFORMS.get(platform_tag)
    if platform_spec is None:
        return None
    cxx11abi, published_pythons = platform_spec
    if extra_pythons is not None:
        extra_prefixes = _UNSLOTH_PREBUILT_EXTRA_CELL_PREFIXES.get(platform_tag)
        if extra_prefixes is not None and filename_prefix not in extra_prefixes:
            return None
        published_pythons = extra_pythons
    if env.get("cxx11abi") != cxx11abi:
        return None
    python_tag = env.get("python_tag")
    if not python_tag:
        return None
    if published_pythons is not None:
        if python_tag not in published_pythons:
            return None
        if (env.get("abi_tag") or python_tag) != python_tag:
            return None
    package_version = _UNSLOTH_PREBUILT_VERSIONS.get(filename_prefix)
    if package_version is None:
        return None

    filename = (
        f"{filename_prefix}-{package_version}"
        f"+cu{env['cuda_major']}torch{asset_torch_mm}"
        f"cxx11abi{env['cxx11abi']}-{python_tag}-{python_tag}"
        f"-{env['platform_tag']}.whl"
    )
    return f"{UNSLOTH_PREBUILT_RELEASE_BASE_URL}/{UNSLOTH_PREBUILT_RELEASE_TAG}/{filename}"


# Cells upstream's pinned SSM wheels publish; others would 404 before source fallback.
_UPSTREAM_SSM_PINS = {
    "causal_conv1d": CAUSAL_CONV1D_PACKAGE_VERSION,
    "mamba_ssm": MAMBA_SSM_PACKAGE_VERSION,
}
_UPSTREAM_SSM_CELLS: dict[tuple[str, str, str], frozenset[str]] = {
    ("linux_x86_64", "11", "FALSE"): frozenset({"2.6"}),
    ("linux_x86_64", "11", "TRUE"): frozenset({"2.6", "2.7"}),
    ("linux_x86_64", "12", "FALSE"): frozenset({"2.6"}),
    ("linux_x86_64", "12", "TRUE"): frozenset({"2.6", "2.7", "2.8", "2.9", "2.10"}),
    ("linux_x86_64", "13", "TRUE"): frozenset({"2.9", "2.10"}),
    ("linux_aarch64", "12", "TRUE"): frozenset({"2.7", "2.8", "2.9", "2.10"}),
    ("linux_aarch64", "13", "TRUE"): frozenset({"2.9", "2.10"}),
}
_UPSTREAM_SSM_PYTHONS = frozenset({"cp310", "cp311", "cp312", "cp313"})


def _upstream_ssm_cell_published(filename_prefix: str, package_version: str, env: dict) -> bool:
    if _UPSTREAM_SSM_PINS.get(filename_prefix) != package_version:
        return True
    torch_mm = prebuilt_wheel_torch_mm(str(env.get("torch_mm")))
    cell = (str(env.get("platform_tag")), str(env.get("cuda_major")), str(env.get("cxx11abi")))
    python_tag = env.get("python_tag")
    return (
        torch_mm in _UPSTREAM_SSM_CELLS.get(cell, frozenset())
        and python_tag in _UPSTREAM_SSM_PYTHONS
        and (env.get("abi_tag") or python_tag) == python_tag
    )


# torch 2.13 headers need C++20; the pinned causal-conv1d and mamba-ssm build at C++17.
PINNED_SOURCE_BUILD_MAX_TORCH = (2, 12)


def pinned_source_build_supported(env: dict[str, str] | None) -> bool:
    try:
        major, minor = (int(part) for part in str((env or {}).get("torch_mm") or "").split(".")[:2])
    except ValueError:
        return True
    return (major, minor) <= PINNED_SOURCE_BUILD_MAX_TORCH


def direct_wheel_url(
    *,
    filename_prefix: str,
    package_version: str,
    release_tag: str,
    release_base_url: str,
    env: dict[str, str] | None,
) -> str | None:
    if env is None or not env.get("cuda_major"):
        return None

    # Try ours first: for torch 2.13+ the upstream asset does not exist.
    ours = unsloth_prebuilt_wheel_url(filename_prefix = filename_prefix, env = env)
    if ours is not None:
        return ours
    if is_windows_wheel_env(env) or not pinned_source_build_supported(env):
        return None
    if not _upstream_ssm_cell_published(filename_prefix, package_version, env):
        return None

    filename = (
        f"{filename_prefix}-{package_version}"
        f"+cu{env['cuda_major']}torch{prebuilt_wheel_torch_mm(env['torch_mm'])}"
        f"cxx11abi{env['cxx11abi']}-{env['python_tag']}-{env['python_tag']}"
        f"-{env['platform_tag']}.whl"
    )
    return f"{release_base_url}/{release_tag}/{filename}"


# Needs the exact torch (per cpp_lib.json)/CUDA pair or attention silently drops; never interpolate rows.
PYTORCH_WHEEL_INDEX_BASE_URL = "https://download.pytorch.org/whl"


def pytorch_wheel_index_base_url() -> str:
    """Read per call; install_python_stack.py, install.sh and setup.ps1 honour the mirror too."""
    return (os.environ.get("UNSLOTH_PYTORCH_MIRROR") or PYTORCH_WHEEL_INDEX_BASE_URL).rstrip("/")


_XFORMERS_WHEEL_VERSIONS: dict[str, dict[str, str]] = {
    # torch 2.7.0 is deliberately absent: its per-interpreter wheels stop at cp312.
    "2.7.1": {"cu126": "0.0.31.post1", "cu128": "0.0.31.post1"},
    "2.8.0": {"cu126": "0.0.32.post2", "cu128": "0.0.32.post2", "cu129": "0.0.32.post2"},
    "2.9.0": {"cu126": "0.0.33.post1", "cu128": "0.0.33.post1", "cu130": "0.0.33.post1"},
    "2.9.1": {"cu126": "0.0.33.post2", "cu128": "0.0.33.post2", "cu130": "0.0.33.post2"},
    "2.10.0": {"cu126": "0.0.34", "cu128": "0.0.34", "cu130": "0.0.34"},
    "2.11.0": {"cu126": "0.0.35", "cu128": "0.0.35", "cu130": "0.0.35"},
    "2.12.0": {"cu126": "0.0.35", "cu128": "0.0.35", "cu130": "0.0.35"},
    "2.13.0": {"cu126": "0.0.35", "cu128": "0.0.35", "cu130": "0.0.35"},
    # 0.0.36 needs MSLK, which has no torch 2.14 build.
    "2.14.0": {"cu126": "0.0.35", "cu128": "0.0.35", "cu130": "0.0.35"},
}

_XFORMERS_STABLE_ABI_FLOOR: tuple[int, ...] = (2, 10, 0)
_XFORMERS_STABLE_ABI_VERSIONS = {"cu126": "0.0.35", "cu128": "0.0.35", "cu130": "0.0.35"}

_XFORMERS_FILENAME_PYTHON_TAGS: tuple[tuple[tuple[int, ...], tuple[int, ...], str], ...] = (
    ((0, 0, 31), (0, 0, 34), "cp39-abi3"),
    ((0, 0, 35), (0, 0, 35), "py39-none"),
)

_XFORMERS_PLATFORM_LEAVES = {
    "linux_x86_64": "manylinux_2_28_x86_64",
    "win_amd64": "win_amd64",
}


def _xformers_version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(version).split("."):
        digits = re.sub(r"[^0-9].*", "", chunk)
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def xformers_filename_python_tag(version: str) -> str | None:
    parsed = _xformers_version_tuple(version)
    if not parsed:
        return None
    for low, high, tag in _XFORMERS_FILENAME_PYTHON_TAGS:
        if low <= parsed <= high:
            return tag
    return None


def xformers_cuda_family(cuda_version: str | None) -> str | None:
    if not cuda_version:
        return None
    parts = str(cuda_version).strip().split(".")
    try:
        major = int(re.sub(r"[^0-9].*", "", parts[0]))
        minor = int(re.sub(r"[^0-9].*", "", parts[1])) if len(parts) > 1 else 0
    except (IndexError, ValueError):
        return None
    return f"cu{major}{minor}"


def xformers_wheel_version(torch_version: str | None, cuda_family: str | None) -> str | None:
    if not torch_version or not cuda_family:
        return None
    release = str(torch_version).split("+", 1)[0].strip()
    exact = _XFORMERS_WHEEL_VERSIONS.get(release, {}).get(cuda_family)
    if exact is not None:
        return exact
    # The version tuple would read a dev suffix as the release, so reject it here.
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", release):
        return None
    if _xformers_version_tuple(release) > _XFORMERS_STABLE_ABI_FLOOR:
        return _XFORMERS_STABLE_ABI_VERSIONS.get(cuda_family)
    return None


def xformers_wheel_url(env: dict[str, str] | None) -> str | None:
    """On None, callers must install nothing: an unpinned xFormers can mismatch torch."""
    if env is None:
        return None
    platform_leaf = _XFORMERS_PLATFORM_LEAVES.get(str(env.get("platform_tag") or ""))
    if platform_leaf is None:
        return None
    family = xformers_cuda_family(env.get("cuda_version"))
    version = xformers_wheel_version(env.get("torch_version"), family)
    if version is None:
        return None
    python_tag = xformers_filename_python_tag(version)
    if python_tag is None:
        return None
    return join_wheel_url(
        pytorch_wheel_index_base_url(),
        f"{family}/xformers-{version}-{python_tag}-{platform_leaf}.whl",
    )


# mslk is only real on the PyTorch index (PyPI's is empty); each release targets one torch minor.
_MSLK_WHEEL_VERSIONS = {
    "2.10": "1.0.0",
    "2.11": "1.1.1",
    "2.12": "1.2.0",
    "2.13": "1.3.0",
    "2.15": "1.4.0",
}
_MSLK_FAMILY_WHEEL_VERSIONS = {("2.11", "cu129"): "1.1.0"}
_MSLK_PLATFORM_LEAVES = {
    "linux_x86_64": "manylinux_2_28_x86_64",
    "linux_aarch64": "manylinux_2_28_aarch64",
}


def mslk_wheel_url(env: dict[str, str] | None) -> str | None:
    if env is None:
        return None
    family = xformers_cuda_family(env.get("cuda_version"))
    release = str(env.get("torch_version") or "").split("+", 1)[0]
    minor = ".".join(release.split(".")[:2])
    version = _MSLK_FAMILY_WHEEL_VERSIONS.get((minor, family)) or _MSLK_WHEEL_VERSIONS.get(minor)
    python_tag = str(env.get("python_tag") or "")
    platform_tag = str(env.get("platform_tag") or "")
    if family is None or version is None or not python_tag:
        return None
    if platform_tag == "win_amd64":
        tail = "py3-none-win_amd64"
    elif platform_tag in _MSLK_PLATFORM_LEAVES:
        tail = f"{python_tag}-{python_tag}-{_MSLK_PLATFORM_LEAVES[platform_tag]}"
    else:
        return None
    # The index serves the local version only percent-encoded; a literal '+' is refused.
    return join_wheel_url(
        pytorch_wheel_index_base_url(), f"{family}/mslk-{version}%2B{family}-{tail}.whl"
    )


def xformers_torch_requirement_unmet() -> tuple[str, str, str] | None:
    try:
        from importlib.metadata import requires, version

        from packaging.requirements import Requirement
        from packaging.version import Version

        xformers_version = version("xformers")
        torch_version = version("torch")
        installed = Version(torch_version)
        declared = requires("xformers") or []
    except Exception:  # noqa: BLE001 -- either package absent, or no packaging
        return None
    for line in declared:
        try:
            requirement = Requirement(line)
            if requirement.name.lower() != "torch":
                continue
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
        except Exception:  # noqa: BLE001 -- a line packaging cannot parse is not a verdict
            continue
        # Local tags are ignored as pip ignores them, so "torch==2.6.0" accepts 2.6.0+cu124.
        if not requirement.specifier.contains(installed, prereleases = True):
            return xformers_version, str(requirement.specifier), torch_version
    return None


def xformers_requires_mslk() -> bool:
    try:
        declared = importlib.metadata.requires("xformers") or []
    except Exception:
        return False
    for line in declared:
        requirement, _, marker = line.partition(";")
        if "extra" in marker:
            continue
        head = requirement.strip()
        for stop in "<>=!~[( ":
            head = head.split(stop, 1)[0]
        if head.lower() == "mslk":
            return True
    return False


def join_wheel_url(base: str, path: str) -> str:
    """Keeps ?query at the end: UNSLOTH_PYTORCH_MIRROR may authenticate by query token."""
    cut = min([i for i in (base.find("?"), base.find("#")) if i >= 0], default = -1)
    if cut < 0:
        return f"{base.rstrip('/')}/{path}"
    return f"{base[:cut].rstrip('/')}/{path}{base[cut:]}"


def redact_url_credentials(url: str) -> str:
    separator = url.find("://")
    if separator < 0:
        return url
    scheme, rest = url[:separator], url[separator + 3 :]
    cut = min([i for i in (rest.find("?"), rest.find("#")) if i >= 0], default = -1)
    if cut >= 0:
        rest = rest[:cut]
    slash = rest.find("/")
    authority, path = (rest[:slash], rest[slash:]) if slash >= 0 else (rest, "")
    at = authority.rfind("@")
    if at >= 0:
        authority = authority[at + 1 :]
    return f"{scheme}://{authority}{path}"


def flash_attn_package_version(torch_mm: str) -> str | None:
    if torch_mm == "2.10":
        # Do not bump: later flash-attn releases dropped most or all torch2.10 wheels.
        return "2.8.1"
    try:
        major, minor = (int(part) for part in torch_mm.split(".", 1))
    except ValueError:
        return None
    if major == 2 and 4 <= minor <= 9:
        return "2.8.3"
    return None


def flash_attn_wheel_url(env: dict[str, str] | None) -> str | None:
    if env is None:
        return None
    # On torch 2.13+ this function returns before direct_wheel_url, so ask for our wheel here.
    ours = unsloth_prebuilt_wheel_url(filename_prefix = "flash_attn", env = env)
    if ours is not None:
        return ours
    if is_windows_wheel_env(env):
        return nvidia_woa_flash_attn_wheel_url(env)
    package_version = flash_attn_package_version(prebuilt_wheel_torch_mm(env["torch_mm"]))
    if package_version is None:
        return None
    return direct_wheel_url(
        filename_prefix = "flash_attn",
        package_version = package_version,
        release_tag = f"v{package_version}",
        release_base_url = FLASH_ATTN_RELEASE_BASE_URL,
        env = env,
    )


_WHEEL_FILENAME_FIELD_RE = re.compile(r"[A-Za-z0-9._+!]+")
# Each picks where uv discovers project config; --project would override it.
_UV_PROJECT_DIR_ENV = ("UV_PROJECT", "UV_WORKING_DIR", "UV_WORKING_DIRECTORY")


def _pyproject_has_uv_table(path: str) -> bool:
    try:
        # novermin -- 3.11; the ImportError fallback below is the guard, which vermin cannot see.
        import tomllib  # novermin
    except ImportError:
        return True
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, ValueError):
        return True
    tool = data.get("tool")
    return isinstance(tool, dict) and "uv" in tool


def _uv_project_config_found() -> bool:
    try:
        directory = os.getcwd()
    except OSError:
        return True
    while True:
        if os.path.isfile(os.path.join(directory, "uv.toml")):
            return True
        pyproject = os.path.join(directory, "pyproject.toml")
        if os.path.isfile(pyproject) and _pyproject_has_uv_table(pyproject):
            return True
        parent = os.path.dirname(directory)
        if parent == directory:
            return False
        directory = parent


_UV_ENV_FALSE = frozenset({"", "0", "false", "f", "no", "n", "off"})


def _uv_env_flag_set(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() not in _UV_ENV_FALSE


def _uv_static_metadata_config(wheel_url: str, config_dir: str) -> bool:
    """Gives uv wheel metadata so a rangeless GitHub asset downloads once (astral-sh/uv#18998)."""
    if os.environ.get("UV_CONFIG_FILE") or _uv_env_flag_set("UV_NO_CONFIG"):
        return False
    if any(os.environ.get(name) for name in _UV_PROJECT_DIR_ENV) or _uv_project_config_found():
        return False
    filename = urllib.parse.unquote(urllib.parse.urlsplit(wheel_url).path.rsplit("/", 1)[-1])
    fields = filename[: -len(".whl")].split("-") if filename.endswith(".whl") else []
    if len(fields) not in (5, 6) or not all(
        _WHEEL_FILENAME_FIELD_RE.fullmatch(f) for f in fields[:2]
    ):
        return False
    name, version = fields[0].replace("_", "-").lower(), fields[1].lower()
    with open(os.path.join(config_dir, "uv.toml"), "w", encoding = "utf-8") as fh:
        fh.write(
            "[[dependency-metadata]]\n"
            f'name = "{name}"\n'
            f'version = "{version}"\n'
            "requires-dist = []\n"
        )
    return True


_UV_OFFLINE_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})
_HF_OFFLINE_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def uv_offline() -> bool:
    return os.environ.get("UV_OFFLINE", "").strip().lower() in _UV_OFFLINE_TRUE_VALUES


# Set to "1" while Studio forced HF offline for an unreachable Hub; then only UV_OFFLINE blocks installs.
HF_OFFLINE_AUTO_ENV = "_UNSLOTH_HF_OFFLINE_AUTO"


def hf_offline_auto_set() -> bool:
    return os.environ.get(HF_OFFLINE_AUTO_ENV, "") == "1"


def package_installs_offline_env() -> bool:
    if hf_offline_auto_set():
        return uv_offline()
    return uv_offline() or any(
        os.environ.get(name, "").strip().lower() in _HF_OFFLINE_TRUE_VALUES
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def use_signed_copies(python_executable: str, wheel_url: str) -> None:
    """Gets signed copies of the package's libraries, as Smart App Control refuses unsigned ones; wheel_url may also be a bare package name."""
    if not smart_app_control_is_on():
        return
    client = Path(__file__).resolve().parents[3] / "unsloth" / "_windows_signed_files.py"
    package = urllib.parse.unquote(wheel_url).rsplit("/", 1)[-1].partition("-")[0]
    try:
        subprocess.run(
            [python_executable, "-I", str(client), package],
            env = utf8_child_env(child_env_without_native_path_secret()),
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            **windows_hidden_subprocess_kwargs(),
        )
    except OSError:
        pass


def install_wheel(
    wheel_url: str,
    *,
    python_executable: str,
    use_uv: bool,
    uv_needs_system: bool = False,
    reinstall: bool = False,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[tuple[str, subprocess.CompletedProcess[str]]]:
    attempts: list[tuple[str, subprocess.CompletedProcess[str]]] = []

    if use_uv and shutil.which("uv"):
        uv_cmd = ["uv", "pip", "install"]
        if uv_needs_system:
            uv_cmd.append("--system")
        uv_cmd.extend(["--python", python_executable, "--no-deps"])
        # Without it an installed same-version build (another CUDA, or a broken copy) is kept.
        if reinstall:
            uv_cmd.append("--reinstall")
        uv_cmd.append(wheel_url)
        config_dir = None
        try:
            config_dir = tempfile.mkdtemp(prefix = "unsloth-uv-")
            # --project, not cwd, so relative UV_CACHE_DIR etc. still resolve here.
            if _uv_static_metadata_config(wheel_url, config_dir):
                uv_cmd[1:1] = ["--project", config_dir]
        except OSError:
            pass
        try:
            result = run(
                uv_cmd,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                env = child_env_without_native_path_secret(),
            )
        finally:
            if config_dir:
                shutil.rmtree(config_dir, ignore_errors = True)
        attempts.append(("uv", result))
        if result.returncode == 0:
            use_signed_copies(python_executable, wheel_url)
            return attempts
        # uv refused the network under UV_OFFLINE; pip has no such switch.
        if uv_offline():
            return attempts

    pip_cmd = [python_executable, "-m", "pip", "install", "--no-deps"]
    if reinstall:
        pip_cmd.append("--force-reinstall")
    pip_cmd.append(wheel_url)
    result = run(
        pip_cmd,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = utf8_child_env(child_env_without_native_path_secret()),
    )
    attempts.append(("pip", result))
    if result.returncode == 0:
        use_signed_copies(python_executable, wheel_url)
    return attempts


def url_exists(url: str) -> bool | None:
    """None when it cannot be checked: a refusal is no proof the wheel is unpublished."""
    try:
        request = urllib.request.Request(url, method = "HEAD")
        with urllib.request.urlopen(request, timeout = 10):
            return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        reason = f"HTTP {exc.code}"
    except (OSError, http.client.HTTPException) as exc:
        reason = str(exc)
    shown = redact_url_credentials(url)
    if shown != url:
        # The error text can echo the userinfo.
        reason = reason if reason.startswith("HTTP ") else "unreachable"
    _logger.warning(
        "url_exists(%s): %s; could not check prebuilt wheel availability", shown, reason
    )
    return None
