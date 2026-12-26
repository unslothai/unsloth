# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

# The standalone installer imports this map.
INSTALL_KIND_BACKENDS: dict[str, str] = {
    "linux-cuda": "cuda",
    "linux-arm64-cuda": "cuda",
    "windows-cuda": "cuda",
    "windows-arm64-cuda": "cuda",
    "linux-rocm": "rocm",
    "windows-hip": "rocm",
    "windows-rocm": "rocm",
    "linux-sycl": "sycl",
    "linux-vulkan": "vulkan",
    "windows-vulkan": "vulkan",
    "windows-arm64-vulkan": "vulkan",
    "linux-cpu": "cpu",
    "linux-arm64": "cpu",
    "windows-cpu": "cpu",
    "windows-arm64": "cpu",
    "macos-arm64": "metal",
    "macos-x64": "metal",
}

# metal is absent: it is the only macOS build.
REQUESTABLE_BACKENDS = ("auto", "cpu", "cuda", "rocm", "vulkan")

# One replaced build per backend: switching back is a rename, not a download.
BACKEND_CACHE_DIR_NAME = ".backend-cache"
PARKABLE_BACKENDS = tuple(sorted(set(INSTALL_KIND_BACKENDS.values())))


def backend_cache_root(install_dir: Path) -> Path:
    inner = Path(install_dir) / BACKEND_CACHE_DIR_NAME
    return inner if inner.is_dir() else Path(install_dir).parent / BACKEND_CACHE_DIR_NAME


def backend_cache_slot(
    install_dir: Path,
    backend: str,
    root: Optional[Path] = None,
) -> Path:
    return (root or backend_cache_root(install_dir)) / f"{Path(install_dir).name}.{backend}"


# Order matters: the first matching token wins.
_ASSET_BACKEND_TOKENS = (
    ("vulkan", "vulkan"),
    ("sycl", "sycl"),
    ("cuda", "cuda"),
    ("rocm", "rocm"),
    ("hip", "rocm"),
    ("macos", "metal"),
    ("cpu", "cpu"),
)


def normalize_backend(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    backend = value.strip().lower()
    if backend == "hip":
        return "rocm"
    if backend in REQUESTABLE_BACKENDS or backend in ("metal", "sycl"):
        return backend
    return None


def normalize_backend_request(value: Any) -> Optional[str]:
    backend = normalize_backend(value)
    return backend if backend in REQUESTABLE_BACKENDS else None


def is_requestable_backend(value: Any) -> bool:
    return normalize_backend_request(value) is not None


def backend_for_install_kind(install_kind: Any) -> Optional[str]:
    if not isinstance(install_kind, str):
        return None
    return INSTALL_KIND_BACKENDS.get(install_kind.strip())


def install_kinds_for_backend(backend: Any) -> frozenset[str]:
    normalized = normalize_backend(backend)
    if normalized is None:
        return frozenset()
    return frozenset(
        kind for kind, kind_backend in INSTALL_KIND_BACKENDS.items() if kind_backend == normalized
    )


def environment_backend_override(primary: Any, legacy_vulkan: Any) -> Optional[str]:
    backend = normalize_backend_request(primary)
    if backend is not None:
        return backend
    if isinstance(legacy_vulkan, str) and legacy_vulkan.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return "vulkan"
    return None


def backend_from_asset_name(asset: Any) -> Optional[str]:
    if not isinstance(asset, str) or not asset:
        return None
    name = asset.lower()
    for token, backend in _ASSET_BACKEND_TOKENS:
        if token in name:
            return backend
    return None


def marker_backend(marker: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not marker:
        return None
    recorded = normalize_backend(marker.get("backend"))
    if recorded is not None:
        return recorded
    from_kind = backend_for_install_kind(marker.get("install_kind"))
    return from_kind if from_kind is not None else backend_from_asset_name(marker.get("asset"))


def marker_backend_request(marker: Optional[Mapping[str, Any]]) -> str:
    """Unknown values are returned verbatim: a newer Unsloth's must not be overwritten."""
    if not marker:
        return "auto"
    recorded = marker.get("backend_request")
    if isinstance(recorded, str) and recorded.strip():
        return normalize_backend_request(recorded) or recorded.strip().lower()
    if bool(marker.get("force_cpu")):
        return "cpu"
    if "llama_backend" not in marker and "vulkan" in str(marker.get("asset") or "").lower():
        # Old markers cannot distinguish chosen Vulkan from automatic Vulkan.
        return "vulkan"
    legacy = marker.get("llama_backend")
    if not isinstance(legacy, str) or legacy in ("", "auto"):
        return "auto"
    return normalize_backend_request(legacy) or legacy.strip().lower()


def marker_backend_was_chosen(marker: Optional[Mapping[str, Any]]) -> bool:
    """Chosen unless plainly auto or unsatisfied, so crash recovery can't swap a chosen Vulkan install for CPU."""
    if not marker:
        return False
    if marker.get("backend_request_unsatisfied"):
        return False
    recorded = marker.get("backend_request")
    if isinstance(recorded, str) and recorded.strip():
        return recorded.strip().lower() != "auto"
    if bool(marker.get("force_cpu")):
        return True
    legacy = marker.get("llama_backend")
    return legacy is not None and legacy not in ("", "auto")
