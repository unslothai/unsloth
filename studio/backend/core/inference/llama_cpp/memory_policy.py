# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""VRAM budgets, KV cache sizing and memory policy constants."""

import ctypes
import os
import re
import sys

from typing import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    Optional,
)
from core.inference.llama_server_args import (
    _LAYER_OFFLOAD_FLAGS,
    _MOE_OFFLOAD_FLAGS,
    _SPLIT_MODE_FLAGS,
    _TENSOR_SPLIT_FLAGS,
    _flag_name,
    _last_flag_value,
    parse_cache_override_per_axis,
    selects_spec_type,
)

import shutil
from core.inference.llama_server_args import _CACHE_TYPE_K_FLAGS, _CACHE_TYPE_V_FLAGS
from typing import Any, NamedTuple, Sequence
from .log import (
    logger,
)


# Below this, draft-mtp regresses vs spec-off; auto mode drops MTP under it.
_MTP_MIN_SIZE_B = 3.0

# Cap GPU occupancy at 97%; the 3% covers fragmentation, per-device CUDA context and MoE routing, not the modelled compute buffer.
_CTX_FIT_VRAM_FRACTION = 0.97

# 8192 floor (llama.cpp 4096 is too short for chat); a result at the search floor is that floor, not a measurement; Metal re-prices from _FIT_FLOOR_MIN_CTX.
_FIT_MIN_CTX = 8192
_FIT_FLOOR_MIN_CTX = 256

# llama.cpp's own --fit floor; without the fitter running, hand over this, not 8192.
_LLAMA_FIT_MIN_CTX = 4096

# _plan_tensor_parallel's no-KV fallback. A GUESS: may shrink Auto, never a request (#9653).
_TP_UNMEASURED_CTX = 4096

# Auto offload context when no GPU subset holds the model; prefers a chat-useful size, kept separate from _FIT_MIN_CTX (search and Apple floor).
_AUTO_OFFLOAD_CTX = 8192

# Share of the GPU budget Auto may give a spilling MoE's context: --fit offloads its routed experts first.
_SPILLED_MOE_CTX_SHARE = 0.25


def _spill_aware_ceiling_enabled() -> bool:
    """Whether an explicit context on a MoE prices the spilled --fit plan (experts on host) for its UI
    ceiling and overcommit notice, as Auto does; UNSLOTH_SPILL_AWARE_CEILING=off restores resident-only."""
    return os.environ.get("UNSLOTH_SPILL_AWARE_CEILING", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# Auto context on unified memory; 65536 is the floor unsloth start agents need.
_APPLE_AUTO_CTX = 65536

# CPU-only Auto may go past _APPLE_AUTO_CTX toward the native window while weights + KV + compute stay
# within this share of total RAM (the rest is the OS, the prompt cache and other apps).
_CPU_AUTO_RAM_SHARE = 0.5


def _blind_plan_ctx_cap_enabled() -> bool:
    """Whether Auto sizes the context to host RAM when no GPU could be enumerated (a Chat only
    install on a ROCm host has no torch to list it, #21554); UNSLOTH_BLIND_PLAN_CTX_CAP=off restores
    the unsized native window."""
    return os.environ.get("UNSLOTH_BLIND_PLAN_CTX_CAP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# Must stay >= fit search floor or the Auto re-check flips --fit off (test pins it). amd-smi vs HIP VRAM totals differing over 10% are different scopes.
_AMD_SMI_TOTAL_TOLERANCE = 0.10

# Flat MTP reserve, used only when GGUF dims are too sparse for _estimate_mtp_overhead_bytes; applied to both the fit budget and the pin.
_MTP_VRAM_RESERVE_FRAC = 0.05


# Left free on every card even at 100%, matching the --fit-target margin llama.cpp keeps.
_VRAM_FLOOR_RESERVE_MIB = 512.0

# llama-server's --fit-target default (1024): what the fallback fitter leaves when unset.
_LLAMA_FIT_TARGET_DEFAULT_MIB = 1024.0
# Extra --fit-target for a load paged on a Windows iGPU, whose GPU share and mapped pages share one
# memory: on a Strix Halo 8 GiB still aborted at warm-up, 16 GiB ran. Linux runs slower with it.
_IGPU_PAGED_FIT_HEADROOM_MIB = 15360


def _auto_fit_target_trim_mib(total_mib: Optional[float], frac: float) -> float:
    """How far below today's Auto --fit margin a card's own budget reserve sits (<= 0).

    Auto hands an offloaded load to llama.cpp's fitter, which keeps 1024 MiB free (plus the
    budget slider's delta) while Studio's own budget keeps max((1 - frac) * total, 512) MiB.
    On a card under ~34 GB that left up to 512 MiB more idle than the budget asks, which on
    an 8 GB card is two to three MoE layers kept in host RAM. Never raises the margin, so
    large cards keep today's value.
    """
    if not total_mib or total_mib <= 0:
        return 0.0
    today = _LLAMA_FIT_TARGET_DEFAULT_MIB + (_CTX_FIT_VRAM_FRACTION - frac) * total_mib
    reserve = max((1.0 - frac) * total_mib, _VRAM_FLOOR_RESERVE_MIB)
    return min(0.0, reserve - today)


def _paged_load_needs_fit_headroom() -> bool:
    """Whether a load paged on an iGPU needs ``_IGPU_PAGED_FIT_HEADROOM_MIB``."""
    return sys.platform == "win32"


# Windows + NVIDIA since driver 536.40: WDDM spills VRAM overflow to host RAM instead of failing, so the reserve matches llama.cpp fit margin.
_WINDOWS_SYSMEM_FALLBACK_RESERVE_MIB = _LLAMA_FIT_TARGET_DEFAULT_MIB
_WINDOWS_SYSMEM_FALLBACK_MAX_FRACTION = 0.125

# WDDM backs GPU allocations with system commit the process never touches (#16015).
_WINDOWS_GPU_UNTOUCHED_COMMIT_MIN_MIB = 2048
# Commit a discrete GPU load leaves free on Windows: Auto sizes to it, and the notices warn under it.
_WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB = 1024
_WINDOWS_GPU_COMMIT_CAP_RESERVE_MIB = _WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB


def _windows_host_commit_headroom_mib() -> Optional[int]:
    """Commit headroom for the pre-launch host check; module-level so tests stub the real reading."""
    from core.inference.diffusion_memory import _windows_commit_headroom_mib
    return _windows_commit_headroom_mib()


class _WindowsPagefile(NamedTuple):
    """Page file mode ("system", "custom" or "none"); growth_mib is commit they can still add."""

    mode: str
    growth_mib: int


_MEMORY_MANAGEMENT_KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"


def _parse_paging_files(lines: Iterable[str]) -> list[tuple[str, Optional[int]]]:
    """(path, maximum MiB) per PagingFiles entry; maximum None when Windows sizes the file."""
    entries = []
    for raw in lines or ():
        line = str(raw or "").strip()
        if not line:
            continue
        parts = line.rsplit(None, 2)
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            path, maximum = parts[0], int(parts[2])
            entries.append((path, maximum if maximum > 0 else None))
        else:
            entries.append((line, None))
    return entries


def _windows_total_ram_mib() -> int:
    try:
        from ctypes import wintypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong)
                for name in (
                    "ullTotalPhys",
                    "ullAvailPhys",
                    "ullTotalPageFile",
                    "ullAvailPageFile",
                    "ullTotalVirtual",
                    "ullAvailVirtual",
                    "ullAvailExtendedVirtual",
                )
            ]

        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return int(status.ullTotalPhys) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        return 0


def _windows_pagefile_disk(path: str, drive: str) -> Optional[tuple[int, int, int]]:
    """(page file, volume, free) MiB or None when unreadable. os.stat reads a locked page file."""
    try:
        current = os.stat(path).st_size
        disk = shutil.disk_usage(drive + "\\")
    except OSError:
        return None
    mib = 1024 * 1024
    return current // mib, disk.total // mib, disk.free // mib


def _windows_pagefile_state() -> Optional[_WindowsPagefile]:
    """Page file setup from the registry; None off Windows or when unreadable."""
    if sys.platform != "win32":
        return None
    try:
        import ntpath
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _MEMORY_MANAGEMENT_KEY) as key:
            try:
                lines, _kind = winreg.QueryValueEx(key, "PagingFiles")
            except FileNotFoundError:
                lines = []
            try:
                automatic = bool(winreg.QueryValueEx(key, "AutomaticManagedPagefile")[0])
            except (FileNotFoundError, OSError):
                automatic = False
        if isinstance(lines, str):
            lines = [lines]
        entries = _parse_paging_files(lines)
        if automatic and not entries:
            entries = [("?:\\pagefile.sys", None)]
        if not entries:
            return _WindowsPagefile("none", 0)
        ram_mib = _windows_total_ram_mib()
        system_drive = (os.environ.get("SystemDrive") or "C:").rstrip("\\")
        managed = False
        growth = 0
        for path, maximum in entries:
            if maximum is None:
                managed = True
            if path.startswith("?:"):
                path = system_drive + path[2:]
            drive = ntpath.splitdrive(path)[0]
            if not drive:
                continue
            sized = _windows_pagefile_disk(path, drive)
            if sized is None:
                continue
            current, disk_total, disk_free = sized
            if maximum is None:
                if not ram_mib:
                    continue
                maximum = min(max(3 * ram_mib, 4096), disk_total // 8)
            # Keep 1 GB of the drive free, as Windows does when growing for a crash dump.
            room = disk_free - 1024
            growth += max(0, min(maximum - current, room))
        return _WindowsPagefile("system" if managed else "custom", growth)
    except Exception as e:  # noqa: BLE001
        logger.debug("Could not read the Windows page file setup: %s", e)
        return None


def _windows_private_memory(pid: int) -> Optional[tuple[int, int]]:
    """(PrivateUsage, PrivateWorkingSetSize) in bytes; None when unreadable (needs Windows 10 1809+).
    psutil's uss and wset both count mmap'd GGUF pages, which would hide untouched commit."""
    from ctypes import wintypes

    class _COUNTERS_EX2(ctypes.Structure):
        _fields_ = (
            [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)]
            + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                    "PrivateUsage",
                    "PrivateWorkingSetSize",
                )
            ]
            + [("SharedCommitUsage", ctypes.c_ulonglong)]
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        counters = _COUNTERS_EX2()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PrivateUsage), int(counters.PrivateWorkingSetSize)
    finally:
        kernel32.CloseHandle(handle)


def _vram_reserve_floor_mib(total_mib: float, *, sysmem_fallback: bool = False) -> float:
    """Floor 512 MiB, capped at the default reserve to keep the budget monotonic; sysmem_fallback raises it and deliberately overrides a 100% budget."""
    floor = min(_VRAM_FLOOR_RESERVE_MIB, (1.0 - _CTX_FIT_VRAM_FRACTION) * total_mib)
    if not sysmem_fallback:
        return floor
    return max(
        floor,
        min(
            _WINDOWS_SYSMEM_FALLBACK_RESERVE_MIB,
            _WINDOWS_SYSMEM_FALLBACK_MAX_FRACTION * total_mib,
        ),
    )


def _vram_usable_mib(
    free_mib: float,
    total_mib: float,
    frac: float,
    *,
    pooled: bool = False,
    sysmem_fallback: bool = False,
) -> float:
    """Pooled budgets already paid every card reserve, so do not charge it again; a probe with no total still keeps a margin."""
    if total_mib and total_mib > 0:
        reserve = max(
            (1.0 - frac) * total_mib,
            _vram_reserve_floor_mib(total_mib, sysmem_fallback = sysmem_fallback),
        )
        return free_mib - reserve
    if pooled:
        return free_mib * frac
    return min(
        free_mib * frac,
        free_mib - _vram_reserve_floor_mib(free_mib, sysmem_fallback = sysmem_fallback),
    )


def _model_memory_settings_or_none() -> Optional[tuple[bool, bool]]:
    try:
        from utils.model_memory_settings import get_model_memory_settings
        return get_model_memory_settings()
    except Exception:
        return None


def _active_vram_fraction() -> float:
    """User VRAM budget, or _CTX_FIT_VRAM_FRACTION if unset; settings clamp it so no NaN or past 1.0. Read per call, so no restart is needed."""
    try:
        from utils.vram_budget_settings import get_vram_budget_fraction
        return get_vram_budget_fraction()
    except Exception:
        # Settings are a convenience; a load must never fail because of them.
        return _CTX_FIT_VRAM_FRACTION


def _kv_bytes_per_elem(cache_type: Optional[str]) -> float:
    """Bytes per KV-cache element for a llama.cpp cache type (f16 default)."""
    return {
        "f32": 4.0,
        "f16": 2.0,
        "bf16": 2.0,
        "q8_0": 34 / 32,
        "q5_1": 0.75,
        "q5_0": 0.6875,
        "q4_1": 0.625,
        "q4_0": 0.5625,
        "iq4_nl": 0.5625,
    }.get((cache_type or "f16").strip().lower(), 2.0)


# Not a CUDA/HIP FlashAttention KV type (ggml_cuda_fattn_kv_type_supported), so attention runs
# on the CPU. q4_1 / q5_0 / q5_1 did too until ggml-org/llama.cpp#28079 added an f16 fallback.
# Mapped to a same-size type that has the kernel, so the KV budget is unchanged (#10336).
_GPU_UNACCELERATED_CACHE_TYPES = {"iq4_nl": "q4_0"}


def _kv_cache_gpu_fallback_warning(
    cache_type_kv: Optional[str],
    gpu_memory_mode: str,
    gpu_layers: int,
    installed_backends: Callable[[], frozenset[str]],
) -> Optional[str]:
    """Warning for a KV cache type that runs attention on the CPU of a CUDA/HIP launch."""
    if cache_type_kv not in _GPU_UNACCELERATED_CACHE_TYPES:
        return None
    if gpu_memory_mode == "manual" and gpu_layers == 0:
        return None
    if not {"cuda", "hip"} & installed_backends():
        return None
    return (
        f"KV cache type {cache_type_kv} has no CUDA/HIP flash-attention kernel, so attention "
        "would fall back to CPU, causing high CPU load and slow generation. Using "
        f"{_GPU_UNACCELERATED_CACHE_TYPES[cache_type_kv]} instead, the same size on the GPU."
    )


# Upper bound on any current tokenizer vocab (output rows) when a truncated header drops the token array; above the 256k of Llama 4 and Gemma 3.
_ASSUMED_MAX_VOCAB = 262144
# Ceiling on float32 activations per micro-batch token for an unreadable header: 4 * n_ff at n_ff = 65536, above the Llama 3.1 405B figure of 53056.
_ASSUMED_MAX_ACTIVATION_WIDTH = 262144


def _pad_kv_cells(cells: int) -> int:
    return ((cells + 255) // 256) * 256


def _kv_cache_cell_layout(n_ctx: int, n_parallel: int, kv_unified: bool) -> tuple[int, int, int]:
    """Return llama.cpp's slot count, stream count, and cells per stream."""
    slots = max(1, n_parallel)
    padded_ctx = _pad_kv_cells(n_ctx)
    streams = 1 if kv_unified else slots
    if padded_ctx <= 0:
        return slots, streams, 0
    cells_per_stream = padded_ctx if kv_unified else _pad_kv_cells(padded_ctx // slots)
    return slots, streams, cells_per_stream


def _env_main_cache_type_for_budget(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Heavier of LLAMA_ARG_CACHE_TYPE_K/_V when not f16, budgeted because the child gets it unbudgeted (f32 under-reserves, quantized skips scratch)."""
    e = os.environ if env is None else env
    # An unset axis is llama.cpp f16 and joins the max; dropping it lets a lone q4_0 V price K as q4 while the child runs f16, under-reserving.
    axis_types = [
        (e.get(var) or "").strip().lower() or "f16"
        for var in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V")
    ]
    if all(t == "f16" for t in axis_types):
        return None
    heaviest = max(axis_types, key = _kv_bytes_per_elem)
    if _kv_bytes_per_elem(heaviest) == _kv_bytes_per_elem("f16"):
        return None
    return heaviest


_KV_STEP_ENV = "UNSLOTH_KV_STEP"
_KV_STEP_AUTO_TARGET_CTX = 131072
_QWEN4_KV_STEP_AUTO_TARGET_CTX = 262144
_QWEN4_CTX_POLICY_ENV = "UNSLOTH_QWEN4_CTX_POLICY"
# A resident Qwen4 plan under this context yields to a capped spill reaching _QWEN4_SPILL_CTX_GAIN x it.
_QWEN4_RESIDENT_MIN_CTX = 65536
_QWEN4_SPILL_CTX_GAIN = 2.0
_QWEN4_SPILL_CTX_CAP = 65536
_QWEN4_SPILLED_MTP_MIN_RESIDENT_SHARE = 0.2
# Under the expert cache MTP lost 13% decode at a 0.204 share on an RTX 3060 12 GB and won 11% at 0.316.
_QWEN4_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE = 0.3
# Flash-Next MTP lost to no drafting at resident expert shares 0.24-0.45 (b13069, expert cache). The 0.5 floor sits
# above the worst loser; shares from 0.5 up to a full fit are unmeasured.
_FLASHNEXT_SPILL_MTP_MIN_RESIDENT_SHARE = 0.5
# f16 KV is kept once it reaches this: a quantized KV cache decodes slower at depth.
_QWEN4_KV_F16_ENOUGH_CTX = 131072
# Qwen3.8-Flash-Next (qwen4exp, not Qwen4): q8_0 KV decodes 18% faster than f16 at depth 0 and no slower at 16K/64K (RTX 4090, UD-Q2_K_XL).
_FLASHNEXT_CACHE_KV_ENV = "UNSLOTH_FLASHNEXT_CACHE_KV"
_FLASHNEXT_CACHE_KV_TYPE = "q8_0"
# unslothai/llama.cpp#501 (first shipped in b13029-mix-3d14997): CUDA sparse FA decode over a q8_0 KV
# cache converts only the selected rows, so q8_0 decodes within ~1-4% of f16 at depth on sm_75+ and
# the floor above is dropped there. Not ROCm / Vulkan / Metal / CPU, nor unknown or custom builds.
_QWEN4_KV_CUDA_STEP_ENV = "UNSLOTH_QWEN4_KV_CUDA_STEP"
_CUDA_SPARSE_QUANT_KV_BUILD = 13029
_CUDA_SPARSE_QUANT_KV_REPO = "unslothai/llama.cpp"
_CUDA_SPARSE_QUANT_KV_MIN_SM = 75


def _apple_auto_ctx_cap(qwen4_measured: bool) -> int:
    if qwen4_measured and _moe_switch(_QWEN4_CTX_POLICY_ENV) != "off":
        return _QWEN4_KV_STEP_AUTO_TARGET_CTX
    return _APPLE_AUTO_CTX


# q8_0 only: q4_0 is never picked automatically (decode at 128K is 41% slower than f16); a user-set q4_0 stays.
_KV_STEP_TYPES = ("q8_0",)


def _kv_step_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return (e.get(_KV_STEP_ENV) or "").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
        "disabled",
    }


def _mtp_slot_pick(cands: Sequence[tuple[int, int]], goal: int) -> int:
    """Most slots that reach the best context or ``goal`` (with no goal, the most slots)."""
    if not cands:
        return 0
    best = max(c for _s, c in cands)
    for s, c in cands:
        if goal <= 0 or c >= best or c >= goal:
            return s
    return cands[-1][0]


def _kv_step_target_ctx(
    requested_ctx: int,
    planned_ctx: int,
    cap: int = 0,
) -> int:
    if requested_ctx > 0:
        return requested_ctx
    if planned_ctx <= 0:
        return 0
    return min(planned_ctx, cap or _KV_STEP_AUTO_TARGET_CTX)


def _kv_step_user_owned(
    request_type: Optional[str],
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    if request_type is not None and request_type.strip().lower() in _VALID_CACHE_TYPES:
        return True
    if _extra_args_set_any_flag(extra_args, _CACHE_TYPE_K_FLAGS | _CACHE_TYPE_V_FLAGS):
        return True
    e = os.environ if env is None else env
    return any(
        (e.get(var) or "").strip() for var in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V")
    )


def _requested_kv_type(request_type: Optional[str]) -> Optional[str]:
    return (request_type or "").strip().lower() or None


def _kv_step_pick(
    reach_at: Callable[[Optional[str]], int],
    target_ctx: int,
    types: Iterable[str],
    *,
    spills_at: Optional[Callable[[Optional[str]], bool]] = None,
    resident_floor: int = 0,
    f16_enough: int = 0,
    spill_mib_at: Optional[Callable[[Optional[str]], Optional[float]]] = None,
) -> tuple[Optional[str], list[tuple[str, int]]]:
    """First type (None = f16, then ``types``) reaching ``target_ctx``, else most; a spill yields to a resident one.

    With ``spill_mib_at``, a spill with no resident type yields to one holding the same context with less spilled.
    """
    order = (None, *types)
    planned: dict[Optional[str], int] = {}
    reaches: list[tuple[str, int]] = []

    def ctx_at(kv_type: Optional[str]) -> int:
        if kv_type not in planned:
            planned[kv_type] = int(reach_at(kv_type) or 0)
            reaches.append((kv_type or "f16", planned[kv_type]))
        return planned[kv_type]

    picked: Optional[str] = None
    best_ctx = -1
    for kv_type in order:
        ctx = ctx_at(kv_type)
        if kv_type is None and f16_enough > 0 and ctx >= f16_enough:
            return None, reaches
        if ctx >= target_ctx:
            picked = kv_type
            break
        if ctx > best_ctx:
            picked, best_ctx = kv_type, ctx
    if spills_at is None or not spills_at(picked):
        return picked, reaches
    need = min(resident_floor, planned[picked]) if resident_floor > 0 else planned[picked]
    for kv_type in order[order.index(picked) + 1 :]:
        if ctx_at(kv_type) >= need and not spills_at(kv_type):
            return kv_type, reaches
    base_spill = spill_mib_at(picked) if spill_mib_at is not None else None
    if base_spill is not None:
        for kv_type in order[order.index(picked) + 1 :]:
            if ctx_at(kv_type) < planned[picked]:
                continue
            spill = spill_mib_at(kv_type)
            if spill is not None and spill < base_spill:
                return kv_type, reaches
    return picked, reaches


def _extra_args_main_cache_type_for_budget(extra_args: Optional[Iterable[str]]) -> Optional[str]:
    """Budget by the heavier axis: resolve_cache_type_kv keeps the last-wins type and under-reserves."""
    k, v = parse_cache_override_per_axis(extra_args)
    candidates = [c for c in (k, v) if c]
    if not candidates:
        return None
    return max(candidates, key = _kv_bytes_per_elem)


def _effective_main_cache_types(
    args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> tuple[str, str]:
    """Effective main K/V cache types after environment and CLI precedence."""
    source_env = os.environ if env is None else env
    env_k = (source_env.get("LLAMA_ARG_CACHE_TYPE_K") or "f16").strip().lower()
    env_v = (source_env.get("LLAMA_ARG_CACHE_TYPE_V") or "f16").strip().lower()
    arg_k, arg_v = parse_cache_override_per_axis(args)
    return (
        (arg_k or env_k).strip().lower(),
        (arg_v or env_v).strip().lower(),
    )


def _planned_main_cache_types(
    cache_type_kv: Optional[str],
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
) -> tuple[str, str]:
    """Main K/V types the loader's managed flags and user extras will produce."""
    args = list(extra_args or ())
    emitted_type = _extra_args_main_cache_type_for_budget(args) or cache_type_kv
    if emitted_type:
        args = [
            "--cache-type-k",
            emitted_type,
            "--cache-type-v",
            emitted_type,
            *args,
        ]
    return _effective_main_cache_types(args, env)


# What kv_cache_type_from_str accepts; module scope so the budget can check it early.
_VALID_CACHE_TYPES = frozenset(
    {"f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f32"}
)


def _planned_scratch_cache_type(
    cache_type_kv: Optional[str],
    extra_args: Optional[Iterable[str]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Scratch is charged only under f16, so take the LIGHTER axis: the heavier one hides a quantized K behind f16 and silently drops the scratch."""
    return min(_planned_main_cache_types(cache_type_kv, extra_args, env), key = _kv_bytes_per_elem)


def _auto_mode_drops_mtp(
    req_mode: Optional[str],
    size_b: Optional[float],
    *,
    has_separate_drafter: bool = False,
) -> bool:
    """Embedded MTP regresses below _MTP_MIN_SIZE_B, so Auto drops it; a separate drafter is kept."""
    if has_separate_drafter:
        return False
    return req_mode == "auto" and size_b is not None and size_b < _MTP_MIN_SIZE_B


# glm5next (upstream glm5-next): MTP covers only the NextN block, so Auto keeps MTP and the fit reserves no copy; old builds retry without speculation.
_MLA_MTP_FAST_ARCHS = frozenset({"glm5next", "glm5-next"})
# Smallest context Auto shrinks to so a fast MLA head still launches.
_FAST_MTP_MIN_CTX = 65536
# Max share of the target-only Auto context a drafter may take at one slot.
_MTP_SLOT_CTX_TRIM = 0.10
_EMBEDDED_MTP_CTX_LOSS_MAX = 0.15


def _embedded_mtp_pays_ctx(ctx_without: int, ctx_with: int) -> bool:
    return (
        0 < ctx_with <= ctx_without
        and ctx_with >= ctx_without * (1 - _EMBEDDED_MTP_CTX_LOSS_MAX)
        and ctx_with >= min(ctx_without, _FAST_MTP_MIN_CTX)
    )


def _drafter_file_pays_ctx(ctx_without: int, ctx_with: int) -> bool:
    """Only the fast-MTP floor: a share bound would drop it on a big card that a spilled card keeps."""
    return 0 < ctx_with <= ctx_without and ctx_with >= min(ctx_without, _FAST_MTP_MIN_CTX)


_REASONING_SLOT_CTX_FLOOR = 32768
# Max reasoning-floor spill share where a dense / hybrid MTP head still pays (T4: 4.2% pays, 7.9% does not).
_SMALL_SPILL_MTP_FRAC = 0.06
_REASONING_SPILL_HOST_SHARE = 0.85


def _reasoning_floor_slot_steps(n_parallel: int) -> list[int]:
    steps: list[int] = []
    s = int(n_parallel)
    while s > 1:
        s = max(1, s // 2)
        steps.append(s)
    return steps


def _reasoning_floor_slots(
    n_parallel: int,
    ctx: int,
    floor: int = _REASONING_SLOT_CTX_FLOOR,
) -> int:
    if n_parallel <= 1 or ctx <= 0 or ctx // n_parallel >= floor:
        return n_parallel
    return next((s for s in _reasoning_floor_slot_steps(n_parallel) if ctx // s >= floor), 1)


def _arch_has_fast_mla_mtp(architecture: Optional[str]) -> bool:
    """Whether this MLA architecture's embedded MTP head is worth promoting in Auto."""
    return bool(architecture) and str(architecture).strip().lower() in _MLA_MTP_FAST_ARCHS


def _arch_mtp_skips_target_kv_copy(architecture: Optional[str]) -> bool:
    """Whether this MLA architecture's MTP context skips the duplicated target KV."""
    return _arch_has_fast_mla_mtp(architecture)


def _mla_mtp_auto_enabled() -> bool:
    """Off by default: MLA MTP runs ~2x slower than no speculation (duplicated KV, indexer recomputed); UNSLOTH_MLA_MTP_ENABLED=1 enables; forced modes ignore it."""
    return os.environ.get("UNSLOTH_MLA_MTP_ENABLED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_SPEC_DRAFT_SAMPLING_ENV = "UNSLOTH_SPEC_DRAFT_SAMPLING"
_SPEC_DRAFT_SAMPLING_FLAGS = frozenset({"--spec-draft-sampling"})


def _extra_args_select_stateful_sampler(extra_args: Optional[Sequence[str]]) -> bool:
    """Mirostat or adaptive-p in the extras: their state updates from the chain's own pick, which
    rejection verification can replace, so those launches keep the greedy draft."""
    mirostat = _last_flag_value(extra_args, frozenset({"--mirostat"}))
    if mirostat is not None and mirostat.strip() not in ("", "0"):
        return True
    samplers = _last_flag_value(extra_args, frozenset({"--samplers"}))
    if samplers and any(
        name.strip().lower() in ("adaptive_p", "adaptive-p", "adaptivep")
        for name in samplers.split(";")
    ):
        return True
    sequence = _last_flag_value(extra_args, frozenset({"--sampler-seq", "--sampling-seq"}))
    return bool(sequence) and "a" in sequence


def _spec_draft_sampling_flags(
    caps: Optional[Mapping[str, Any]],
    extra_args: Optional[Sequence[str]],
    env: Optional[Mapping[str, str]] = None,
) -> list[str]:
    """``--spec-draft-sampling probabilistic`` for an MTP launch: at T > 0 the draft is sampled and
    the target verifies it by rejection sampling, so its output distribution is unchanged and more
    drafts are accepted; T = 0 stays greedy inside llama-server. Never overrides a user choice."""
    env = os.environ if env is None else env
    if not (caps or {}).get("supports_spec_draft_sampling"):
        return []
    if str(env.get(_SPEC_DRAFT_SAMPLING_ENV) or "").strip().lower() in ("greedy", "0", "off"):
        return []
    if env.get("LLAMA_ARG_SPEC_DRAFT_SAMPLING"):
        return []
    if _extra_args_set_any_flag(extra_args, _SPEC_DRAFT_SAMPLING_FLAGS):
        return []
    try:
        if _extra_args_select_stateful_sampler(extra_args):
            return []
    except ValueError:
        return []  # a sampler flag with no value: leave the choice to llama-server's default
    return ["--spec-draft-sampling", "probabilistic"]


def _extra_args_set_spec_type(extra_args: Optional[Iterable[str]]) -> bool:
    """User passed --spec-type / --spec-default? llama-server takes one
    --spec-type (comma-separated to chain), so suppress auto-emit."""
    return selects_spec_type(extra_args)


# Shared with llama_server_args so detection and stripping cannot drift.
_GPU_OFFLOAD_OVERRIDE_FLAGS = _LAYER_OFFLOAD_FLAGS
# Extras keeping weights on CPU regardless of -ngl; -ncmoe 0 places nothing, so it is parsed.
_CPU_MOE_COUNT_FLAGS = frozenset({"-ncmoe", "--n-cpu-moe"})
# Dense twin of -ncmoe: a positive -ncffn moves the first N layers' FFN to CPU.
_CPU_FFN_COUNT_FLAGS = frozenset({"-ncffn", "--n-cpu-ffn"})
# Fitter controls Studio never sets on Metal; a launch with one escapes the Metal memory probe.
_FIT_CTX_FLAGS = frozenset({"-fitc", "--fit-ctx"})
_FIT_CONTROL_FLAGS = frozenset({"-fitt", "--fit-target"}) | _FIT_CTX_FLAGS
_FIT_CONTROL_ENV_VARS = ("LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_FIT_CTX")
_CPU_PLACEMENT_PRESENCE_FLAGS = (_MOE_OFFLOAD_FLAGS - _CPU_MOE_COUNT_FLAGS) | frozenset(
    {"-ot", "--override-tensor"}
)
_CPU_PLACEMENT_FLAGS = _MOE_OFFLOAD_FLAGS | frozenset({"-ot", "--override-tensor"})
# Pass-through that re-places what a fit priced: the fitter, split, remote (RPC) devices,
# draft tensors moved onto a card of their own, or an unpriced vocoder GGUF.
_VRAM_FIT_VOIDING_FLAGS = (
    frozenset(
        {
            "-fit",
            "--fit",
            "--rpc",
            "-otd",
            "--override-tensor-draft",
            "--spec-draft-override-tensor",
            "-mv",
            "--model-vocoder",
        }
    )
    | _FIT_CONTROL_FLAGS
    | _TENSOR_SPLIT_FLAGS
    | _SPLIT_MODE_FLAGS
)
_VRAM_FIT_VOIDING_ENV_VARS = (
    "LLAMA_ARG_FIT",
    "LLAMA_ARG_RPC",
    *_FIT_CONTROL_ENV_VARS,
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_SPLIT_MODE",
)
_THREAD_OVERRIDE_FLAGS = frozenset({"-t", "--threads"})
_GENERATION_CPU_AFFINITY_FLAGS = frozenset({"-C", "--cpu-mask", "-Cr", "--cpu-range"})
_TENSOR_SPLIT_FLAGS = frozenset({"--tensor-split", "-ts"})
_LLAMA_ARG_TRUE_VALUES = frozenset({"on", "enabled", "true", "1"})


def _extra_args_set_any_flag(extra_args: Optional[Iterable[str]], flags: Collection[str]) -> bool:
    if not extra_args:
        return False
    for raw in extra_args:
        flag = _flag_name(str(raw))
        if flag in flags:
            return True
    return False


def _explicit_device_ordinals_needed(extra_args: Optional[Iterable[str]]) -> Optional[int]:
    """Leading child GPU ordinals the device flags name (highest ordinal + 1, or tensor-split
    length); 0 when none named, None if unreadable or CPU only; argv wins over LLAMA_ARG_*."""
    try:
        device = _last_flag_value(extra_args, frozenset({"--device", "-dev"}))
        main_gpu = _last_flag_value(extra_args, frozenset({"--main-gpu", "-mg"}))
        split = _last_flag_value(extra_args, _TENSOR_SPLIT_FLAGS)
    except ValueError:
        return None
    device = device or str(os.environ.get("LLAMA_ARG_DEVICE", "")).strip() or None
    main_gpu = main_gpu or str(os.environ.get("LLAMA_ARG_MAIN_GPU", "")).strip() or None
    split = split or str(os.environ.get("LLAMA_ARG_TENSOR_SPLIT", "")).strip() or None
    need = 0
    for token in (device or "").split(","):
        token = token.strip()
        if not token:
            continue
        # CPU only ("none", like "cpu"): the child uses no GPU, so no GPU subset may be priced lighter.
        if token.lower() == "none":
            return None
        match = re.fullmatch(r"[A-Za-z]+(\d+)", token)
        if match is None:
            return None
        need = max(need, int(match.group(1)) + 1)
    if main_gpu is not None:
        try:
            need = max(need, int(main_gpu) + 1)
        except ValueError:
            return None
    if split is not None:
        need = max(need, len([part for part in re.split(r"[,/]", split) if part.strip()]))
    return need


_OVERRIDE_TENSOR_FLAGS: frozenset = frozenset(
    {
        "-ot",
        "--override-tensor",
        "-otd",
        "--override-tensor-draft",
        "--spec-draft-override-tensor",
    }
)


def _override_targets_host(value: str) -> bool:
    """Whether an ``--override-tensor`` value sends any tensor to host memory
    (``CPU``, ``CPU_REPACK``, ``CUDA_Host``, ...), not only to GPUs."""
    targets = [
        part.rsplit("=", 1)[-1].strip().lower() for part in str(value).split(",") if "=" in part
    ]
    return any(t.startswith("cpu") or t.endswith("_host") for t in targets)


# Only a libllama with the reuse change reads this variable (=0 turns the change off again).
_MOE_CACHE_PROMPT_REUSE_ENV = "LLAMA_MOE_CACHE_PROMPT_REUSE"
_MOE_CACHE_PROMPT_REUSE_RE = re.compile(rb"LLAMA_MOE_CACHE_PROMPT_REUSE\x00")
# llama.cpp copies memory-mapped experts into host memory for the device lookup only when they plus
# max(2 GiB, 1/16 of them) fit the available RAM (llama-moe-cache.cpp materialize_mapped).
_MOE_CACHE_MATERIALIZE_MIN_MARGIN = 2 * 1024**3
# cudaMemcpyBatchAsync (CUDA 12.8) is what lets mapped host memory join the batched copy.
_CUDA_BATCH_COPY_TOOLKIT = (12, 8)
# =0 on either leaves the mapped experts pageable on CUDA too (no device lookup, or no host copy).
_MOE_CACHE_MAPPING_ENVS = ("LLAMA_MOE_CACHE_DEVICE", "LLAMA_MOE_CACHE_MATERIALIZE")
# "on" prices the rollback copies for a dense / hybrid in-file MTP head again.
_MTP_ROLLBACK_RESERVE_ENV = "UNSLOTH_MTP_ROLLBACK_RESERVE"
_MTP_SLOTS_CTX_FIRST_ENV = "UNSLOTH_MTP_SLOTS_CTX_FIRST"
_MOE_SWITCH_ON = frozenset({"1", "on", "true", "yes", "force"})
_MOE_SWITCH_OFF = frozenset({"0", "off", "false", "no", "never"})


def _moe_switch(name: str, env: Optional[Mapping[str, str]] = None) -> str:
    """``"on"``, ``"off"`` or ``"auto"`` for one of the MoE override env vars."""
    raw = str((os.environ if env is None else env).get(name) or "").strip().lower()
    if raw in _MOE_SWITCH_ON:
        return "on"
    if raw in _MOE_SWITCH_OFF:
        return "off"
    return "auto"


# unslothai/llama.cpp #268 from 2ed8d09 to b68bf323 seeds the MoE cache before the direct-I/O uploads
# are flushed: garbage output (#22062) once the mapped experts exceed 1.2x free RAM. Exact tags only:
# the -mix- hash covers the pins, and the fixed set reuses the same b130xx bases.
_MOE_CACHE_DIRECT_IO_ENV = "LLAMA_MOE_CACHE_DIRECT_IO"
_MOE_CACHE_DIRECT_IO_GUARD_ENV = "UNSLOTH_MOE_CACHE_DIRECT_IO_GUARD"
_MOE_CACHE_DIRECT_IO_BAD_TAGS = frozenset(
    {"b13029-mix-3d14997", "b13042-mix-4eb7550", "b13043-mix-0991e41", "b13043-mix-6501605"}
)


def _prebuilt_moe_cache_direct_io_broken(binary: Optional[str]) -> bool:
    """Whether the installed managed prebuilt is a build with the #268 direct-I/O seed bug. Never raises."""
    if not binary:
        return False
    try:
        from utils.llama_cpp_freshness import read_install_marker

        marker = read_install_marker(binary) or {}
        repo = marker.get("binary_repo") or marker.get("published_repo")
        tag = str(marker.get("binary_release_tag") or marker.get("release_tag") or "")
        return repo == _CUDA_SPARSE_QUANT_KV_REPO and tag in _MOE_CACHE_DIRECT_IO_BAD_TAGS
    except Exception as exc:  # noqa: BLE001 -- unknown build: leave llama.cpp's default
        logger.debug("MoE cache direct-I/O build probe failed: %s", exc)
        return False


def _guard_moe_cache_direct_io(
    cmd: Sequence[str],
    env: dict,
    binary: Optional[str] = None,
) -> bool:
    """Set LLAMA_MOE_CACHE_DIRECT_IO=0 (cache stays on) when cmd uses the MoE cache on an affected
    prebuilt (#22062). A non-empty user value wins (llama.cpp reads empty as unset).
    UNSLOTH_MOE_CACHE_DIRECT_IO_GUARD=off disables it, =on forces it for any build."""
    switch = _moe_switch(_MOE_CACHE_DIRECT_IO_GUARD_ENV)
    if switch == "off" or env.get(_MOE_CACHE_DIRECT_IO_ENV):
        return False
    if not any(a == "--moe-cache-mib" or str(a).startswith("--moe-cache-mib=") for a in cmd):
        return False
    if switch != "on" and not _prebuilt_moe_cache_direct_io_broken(
        binary or (cmd[0] if cmd else None)
    ):
        return False
    env[_MOE_CACHE_DIRECT_IO_ENV] = "0"
    logger.info(
        "MoE cache: this llama.cpp build can fill the expert cache with garbage when direct I/O "
        "turns on (low free RAM, #22062); launching with %s=0, the cache stays on. "
        "%s=off to skip.",
        _MOE_CACHE_DIRECT_IO_ENV,
        _MOE_CACHE_DIRECT_IO_GUARD_ENV,
    )
    return True


def _spilled_moe_auto_ctx(
    floor: int,
    ceiling: int,
    budget_bytes: float,
    dense_bytes: float,
    ctx_bytes: Callable[[int], float],
    grow_bytes: Callable[[int], float],
    *,
    share: Optional[float] = None,
    step: int = 256,
    holds: Optional[Callable[[int], bool]] = None,
) -> int:
    """Largest ctx in [floor, ceiling] that fits the budget beside dense_bytes, with growth within share and
    ``holds(ctx)`` true; else floor."""
    if ceiling <= floor or budget_bytes <= 0 or dense_bytes <= 0:
        return floor
    share = _SPILLED_MOE_CTX_SHARE if share is None else share

    def _fits(ctx: int) -> bool:
        return (
            grow_bytes(ctx) <= share * budget_bytes
            and dense_bytes + ctx_bytes(ctx) <= budget_bytes
            and (holds is None or holds(ctx))
        )

    lo, hi = floor // step, ceiling // step
    if hi <= lo or not _fits(lo * step):
        return floor
    if _fits(hi * step):
        return max(floor, hi * step)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _fits(mid * step):
            lo = mid
        else:
            hi = mid
    return max(floor, lo * step)
