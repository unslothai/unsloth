# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: PAL SDMA copies can overtake kernels (ROCm/rocm-systems#12571)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, MutableMapping, Optional, Union

PAL_DISABLE_SDMA_ENV = "PAL_DISABLE_SDMA"
AMD_SERIALIZE_COPY_ENV = "AMD_SERIALIZE_COPY"
AMD_SERIALIZE_COPY_DEFAULT = "3"

# Lets a worker strip an inherited default (#20432).
AMD_SERIALIZE_COPY_MARKER_ENV = "UNSLOTH_AMD_SERIALIZE_COPY_DEFAULTED"

# MiB. Else HIP keeps freed GPU memory.
GPU_RESOURCE_CACHE_ENV = "GPU_RESOURCE_CACHE_SIZE"
GPU_RESOURCE_CACHE_DEFAULT = "64"
GPU_RESOURCE_CACHE_MARKER_ENV = "UNSLOTH_GPU_RESOURCE_CACHE_DEFAULTED"
LLAMA_RESOURCE_CACHE_SWITCH_ENV = "UNSLOTH_LLAMA_RESOURCE_CACHE"
# AMD's default: an eighth of the card.
LLAMA_RESOURCE_CACHE_ENV = "GPU_MAX_RESOURCE_CACHE_SIZE"
LLAMA_RESOURCE_CACHE_MIB = "1024"
# On a full card, where prompt buffers would otherwise land in system RAM.
LLAMA_RESOURCE_CACHE_FULL_CARD_MIB = "64"
_SMALL_PC_BYTES = 40 * 1024**3
_APU_ARCHES = frozenset({"gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"})


def strip_copy_serialize_default(env: MutableMapping[str, str]) -> bool:
    if (
        env.pop(GPU_RESOURCE_CACHE_MARKER_ENV, None) == "1"
        and env.get(GPU_RESOURCE_CACHE_ENV) == GPU_RESOURCE_CACHE_DEFAULT
    ):
        del env[GPU_RESOURCE_CACHE_ENV]
    if env.pop(AMD_SERIALIZE_COPY_MARKER_ENV, None) != "1":
        return False
    if env.get(AMD_SERIALIZE_COPY_ENV) != AMD_SERIALIZE_COPY_DEFAULT:
        return False
    del env[AMD_SERIALIZE_COPY_ENV]
    return True


def limit_llama_resource_cache(
    env: MutableMapping[str, str],
    lib_dir: Union[str, Path],
    *,
    platform: Optional[str] = None,
) -> bool:
    if (platform or sys.platform) != "win32":
        return False
    if GPU_RESOURCE_CACHE_ENV in env or LLAMA_RESOURCE_CACHE_ENV in env:
        return False
    if env.get(LLAMA_RESOURCE_CACHE_SWITCH_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not os.path.isfile(os.path.join(lib_dir, "ggml-hip.dll")):
        return False
    env[LLAMA_RESOURCE_CACHE_ENV] = LLAMA_RESOURCE_CACHE_MIB
    return True


def keep_less_freed_vram(env: MutableMapping[str, str]) -> bool:
    """Only over Studio's own limit: HIP reports the memory it keeps as free, so nothing plans around it."""
    if (
        LLAMA_RESOURCE_CACHE_ENV in os.environ
        or env.get(LLAMA_RESOURCE_CACHE_ENV) != LLAMA_RESOURCE_CACHE_MIB
    ):
        return False
    env[LLAMA_RESOURCE_CACHE_ENV] = LLAMA_RESOURCE_CACHE_FULL_CARD_MIB
    return True


def training_worker_copy_serialize_env(environ: Optional[MutableMapping[str, str]] = None) -> dict:
    """0, not unset: core.inference re-applies it."""
    env = os.environ if environ is None else environ
    try:
        if (
            env.get(AMD_SERIALIZE_COPY_MARKER_ENV) == "1"
            and env.get(AMD_SERIALIZE_COPY_ENV) == AMD_SERIALIZE_COPY_DEFAULT
        ):
            return {AMD_SERIALIZE_COPY_ENV: "0"}
    except Exception:  # noqa: BLE001 - a spawn default must never stop a training start
        pass
    return {}


def _installed_torch_version() -> Optional[str]:
    try:
        from importlib.metadata import version
        return version("torch")
    except Exception:  # noqa: BLE001 - no torch, or unreadable metadata
        return None


def _is_rocm_torch(torch_version: Optional[str]) -> bool:
    return bool(torch_version) and "rocm" in str(torch_version).lower()


def apply_windows_rocm_pal_defaults(
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    platform: Optional[str] = None,
    torch_version: Optional[Callable[[], Optional[str]]] = None,
) -> Optional[str]:
    """Must precede HIP init."""
    env = os.environ if environ is None else environ
    try:
        if (platform or sys.platform) != "win32":
            return None
        if PAL_DISABLE_SDMA_ENV in env:
            return None
        if not _is_rocm_torch((torch_version or _installed_torch_version)()):
            return None
        env[PAL_DISABLE_SDMA_ENV] = "1"
        return PAL_DISABLE_SDMA_ENV
    except Exception:  # noqa: BLE001 - a startup default must never stop the server
        return None


def apply_windows_rocm_copy_serialize_default(
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    platform: Optional[str] = None,
    torch_version: Optional[Callable[[], Optional[str]]] = None,
) -> Optional[str]:
    """Windows ROCm same-seed fix; must precede HIP init."""
    env = os.environ if environ is None else environ
    try:
        if (platform or sys.platform) != "win32":
            return None
        if AMD_SERIALIZE_COPY_ENV in env:
            return None
        if not _is_rocm_torch((torch_version or _installed_torch_version)()):
            return None
        env[AMD_SERIALIZE_COPY_ENV] = AMD_SERIALIZE_COPY_DEFAULT
        if env is os.environ:
            env[AMD_SERIALIZE_COPY_MARKER_ENV] = "1"
        return AMD_SERIALIZE_COPY_ENV
    except Exception:  # noqa: BLE001 - a startup default must never stop the server
        return None


def _small_ram_apu_only() -> bool:
    import psutil

    ram = psutil.virtual_memory().total
    if ram > _SMALL_PC_BYTES:
        return False
    from utils.hardware.hardware import _windows_amd_adapter_records_by_luid

    cards = _windows_amd_adapter_records_by_luid()
    set_aside = sum(int(card.get("dedicated_memory_bytes") or 0) for card in cards.values())
    return (
        bool(cards)
        and ram + set_aside <= _SMALL_PC_BYTES
        and all(card.get("gfx") in _APU_ARCHES for card in cards.values())
    )


def apply_windows_rocm_small_ram_default(
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    platform: Optional[str] = None,
    torch_version: Optional[Callable[[], Optional[str]]] = None,
) -> Optional[str]:
    env = os.environ if environ is None else environ
    try:
        if (platform or sys.platform) != "win32" or GPU_RESOURCE_CACHE_ENV in env:
            return None
        if not _is_rocm_torch((torch_version or _installed_torch_version)()):
            return None
        if not _small_ram_apu_only():
            return None
        env[GPU_RESOURCE_CACHE_ENV] = GPU_RESOURCE_CACHE_DEFAULT
        if env is os.environ:
            env[GPU_RESOURCE_CACHE_MARKER_ENV] = "1"
        return GPU_RESOURCE_CACHE_ENV
    except Exception:  # noqa: BLE001 - a startup default must never stop the server
        return None


def apply_linux_shared_ram_copy_default() -> bool:
    """Loaded by path: importing unsloth loads torch."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import importlib.util
        spec = importlib.util.find_spec("unsloth")
        for folder in list(getattr(spec, "submodule_search_locations", None) or ()):
            path = os.path.join(folder, "_rocm_shared_ram_copies.py")
            if os.path.isfile(path):
                file_spec = importlib.util.spec_from_file_location(
                    "_unsloth_rocm_shared_ram_copies", path
                )
                module = importlib.util.module_from_spec(file_spec)
                file_spec.loader.exec_module(module)
                return module.install()
    except Exception:  # noqa: BLE001 - a startup default must never stop the server
        pass
    return False


def apply_windows_rocm_runtime_defaults(
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    platform: Optional[str] = None,
    torch_version: Optional[Callable[[], Optional[str]]] = None,
) -> list:
    env = os.environ if environ is None else environ
    names = [
        name
        for name in (
            apply_windows_rocm_pal_defaults(env, platform = platform, torch_version = torch_version),
            apply_windows_rocm_copy_serialize_default(
                env, platform = platform, torch_version = torch_version
            ),
            apply_windows_rocm_small_ram_default(
                env, platform = platform, torch_version = torch_version
            ),
        )
        if name
    ]
    try:
        torch = sys.modules.get("torch")
        if names and environ is None and torch is not None and torch.cuda.is_initialized():
            print(
                f"Unsloth: {', '.join(names)} set after the HIP runtime started; it applies from the next "
                "process. Import core.inference (or set it) before the first GPU call.",
                file = sys.stderr,
            )
    except Exception:  # noqa: BLE001 - a default must never stop the import
        pass
    return names
