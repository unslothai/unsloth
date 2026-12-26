# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm (PAL) runtime defaults that must be in the environment before HIP initialises.

On Windows the HIP runtime runs on PAL, which issues device-to-host and host-to-device copies on the SDMA engine.
A copy enqueued after ``hipEventRecord`` on the same stream can then run before a kernel enqueued earlier on that
stream when the kernel reaches its buffer through a by-value struct argument, which is how PyTorch's elementwise and
reduction kernels receive their pointers (ROCm/rocm-systems#12571, fix pending in #12952). The result is silent: a
blocking ``tensor.cpu()`` returns the pre-kernel bytes, and an upload into a freed block is overwritten by the
earlier kernel. On a gfx1151 runner with torch 2.11.0+rocm7.14.0 (HIP 7.14.60850) the sequence was wrong in 100 of
100 reads and 100 of 100 uploads, and clean in 0 of 200 with ``PAL_DISABLE_SDMA=1``, which routes the copies onto
the compute queue behind a barrier. The same setting measured inside the A/A spread on a Qwen-Image-2.1 render.

The value is a default: an explicit ``PAL_DISABLE_SDMA`` (including ``0``) is left alone.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, MutableMapping, Optional

PAL_DISABLE_SDMA_ENV = "PAL_DISABLE_SDMA"
# HIP runtime flag: 3 waits for each copy before and after it is enqueued, so no copy overlaps the kernels around it.
AMD_SERIALIZE_COPY_ENV = "AMD_SERIALIZE_COPY"
AMD_SERIALIZE_COPY_DEFAULT = "3"

# Inherited with Studio's default, so a spawned worker that sees the value as preset still strips it (#20432).
AMD_SERIALIZE_COPY_MARKER_ENV = "UNSLOTH_AMD_SERIALIZE_COPY_DEFAULTED"

# HIP keeps freed GPU memory up to an eighth of what Windows shares with the GPU: 3 GB of a 32 GB PC, which neither
# torch.cuda.empty_cache() nor another program gets back. In MiB.
GPU_RESOURCE_CACHE_ENV = "GPU_RESOURCE_CACHE_SIZE"
GPU_RESOURCE_CACHE_DEFAULT = "64"
GPU_RESOURCE_CACHE_MARKER_ENV = "UNSLOTH_GPU_RESOURCE_CACHE_DEFAULTED"
_SMALL_PC_BYTES = 40 * 1024**3
# Radeon GPUs inside a processor that Studio's Windows PyTorch runs on; never sold as a card.
_APU_ARCHES = frozenset({"gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"})


def strip_copy_serialize_default(env: MutableMapping[str, str]) -> bool:
    """Drop Studio's own ``AMD_SERIALIZE_COPY`` and ``GPU_RESOURCE_CACHE_SIZE`` defaults from a llama-server env; a user's value stays."""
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


def training_worker_copy_serialize_env(environ: Optional[MutableMapping[str, str]] = None) -> dict:
    """Explicit ``AMD_SERIALIZE_COPY=0``, not removal (core.inference re-applies it); 3 made a LoRA step 13% slower."""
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
    """The installed torch distribution's version string, read from metadata (torch is not imported)."""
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
    """Set ``PAL_DISABLE_SDMA=1`` for a Windows process that runs a ROCm build of torch, unless already set.

    Returns the name of the variable it set, else None. Must run before torch (or anything else) initialises HIP;
    spawned children inherit it through the environment. Never raises.
    """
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
    """Set ``AMD_SERIALIZE_COPY=3`` for a Windows process that runs a ROCm build of torch, unless already set.
    On Windows ROCm one seed rendered different images call to call, sometimes visibly broken; 3 made every
    render identical at the same speed. Same contract as :func:`apply_windows_rocm_pal_defaults`: before HIP
    initialises, inherited by children, an explicit value (including ``0``) wins, never raises.
    """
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
    """A PC with at most 40 GB of memory whose only AMD GPUs are part of the processor. What the firmware sets aside for
    the GPU counts: with 96 of 128 GB set aside Windows shows 32 GB of RAM, and freed GPU memory is no loss there."""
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
    """Ryzen AI PCs with little RAM under Windows: HIP gives freed memory back (``GPU_RESOURCE_CACHE_SIZE=64``).
    Same contract as :func:`apply_windows_rocm_pal_defaults`."""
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
    """The default of ``unsloth/_rocm_shared_ram_copies.py`` (Ryzen AI under Linux) for this process and its children.
    Loaded by path: importing unsloth loads torch. Never raises."""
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
    """The defaults above, for processes that skip main.py (``core.inference`` calls this on import). Without them
    a Windows gfx1151 Qwen-Image-2.1 render gave NaN latents on 3 of 4 renders. Returns the names it set; warns on
    stderr if HIP already started (read once). Never raises."""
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
