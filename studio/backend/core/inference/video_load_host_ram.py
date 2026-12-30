# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sizes Inductor's compile workers so they leave host RAM to pin weights such as the text encoder."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

COMPILE_POOL_HOST_RAM_ENV = "UNSLOTH_VIDEO_COMPILE_POOL_HOST_RAM"
COMPILE_POOL_PIN_ROOM_ENV = "UNSLOTH_VIDEO_COMPILE_POOL_PIN_ROOM"
# RssAnon of one worker, rounded up.
COMPILE_WORKER_MIB = 400
_MIB = 1 << 20
_capped_to: Optional[int] = None
# Inductor's compile_threads before the first cap; None = decided at its first compile.
_original_threads: Any = None


def _env_off(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")


def _file_mapped_ranges() -> list:
    out = []
    try:
        with open("/proc/self/maps", "r", encoding = "utf-8", errors = "replace") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                path = parts[5].strip()
                # Pinned chunks map /dev/nvidia* or /dev/zero; memfd and SysV segments are shared memory.
                if not path.startswith("/") or path.startswith(("/dev/", "/memfd:", "/SYSV")):
                    continue
                start, end = parts[0].split("-", 1)
                out.append((int(start, 16), int(end, 16)))
    except Exception:  # noqa: BLE001 - not Linux, or no procfs
        return []
    out.sort()
    return out


def mapped_host_mib(modules: Any) -> int:
    """MiB of mmapped host weights: MemAvailable still counts this page cache as free."""
    return _mapped_host_bytes(modules) // _MIB


def _mapped_host_bytes(modules: Any) -> int:
    import bisect

    ranges = _file_mapped_ranges()
    if not ranges:
        return 0
    starts = [r[0] for r in ranges]
    spans = []
    values = modules.values() if isinstance(modules, dict) else (modules or ())
    for module in values:
        try:
            tensors = list(module.parameters()) + list(module.buffers())
        except Exception:  # noqa: BLE001 - a path, a config, None
            continue
        for tensor in tensors:
            for part in _host_parts(tensor):
                try:
                    ptr = part.data_ptr()
                    i = bisect.bisect_right(starts, ptr) - 1
                    if ptr and part.numel() and i >= 0 and ptr < ranges[i][1]:
                        last = sum((n - 1) * step for n, step in zip(part.shape, part.stride()))
                        spans.append((ptr, ptr + (last + 1) * part.element_size()))
                except Exception:  # noqa: BLE001
                    continue
    # Not whole storages: a file mapped whole is one storage behind every weight in it.
    total = end = 0
    for start, stop in sorted(spans):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def _mapped_on_windows(tensor: Any) -> bool:
    import ctypes
    from ctypes import wintypes

    class _MemoryInfo(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", wintypes.DWORD),
            ("PartitionId", wintypes.WORD),
            ("RegionSize", ctypes.c_size_t),
            ("State", wintypes.DWORD),
            ("Protect", wintypes.DWORD),
            ("Type", wintypes.DWORD),
        ]

    info = _MemoryInfo()
    query = ctypes.windll.kernel32.VirtualQuery
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    query.restype = ctypes.c_size_t
    size = ctypes.sizeof(info)
    return bool(query(tensor.data_ptr(), ctypes.byref(info), size)) and info.Type == 0x40000


def weights_in_file(module: Any) -> bool:
    """Whether nearly all of a module on the host is still a view of its model file, which costs no RAM of its own."""
    parts = {id(t): t for t in (*module.parameters(), *module.buffers())}.values()
    total = sum(t.numel() * t.element_size() for t in parts)
    if not total or any(t.device.type != "cpu" for t in parts):
        return False
    if sys.platform == "win32":
        mapped = sum(t.numel() * t.element_size() for t in parts if _mapped_on_windows(t))
    else:
        mapped = _mapped_host_bytes([module])
    return mapped >= total * 0.95


def _host_parts(tensor: Any, depth: int = 0) -> list:
    """A torchao int8 / fp8 tensor has no storage of its own; its inner tensors do."""
    flatten = getattr(type(tensor), "__tensor_flatten__", None)
    if flatten is not None and depth < 4:
        try:
            names, _ctx = tensor.__tensor_flatten__()
            inner = [getattr(tensor, name, None) for name in names]
            if inner:
                return [s for t in inner if t is not None for s in _host_parts(t, depth + 1)]
        except Exception:  # noqa: BLE001
            pass
    try:
        return [tensor] if tensor.device.type == "cpu" else []
    except Exception:  # noqa: BLE001
        return []


def compile_workers_for_host(
    current: Any,
    *,
    available_mib: Optional[int],
    pending_mib: int,
    reserve_mib: int,
    worker_mib: int = COMPILE_WORKER_MIB,
) -> Optional[int]:
    """None keeps Inductor's count; 1 compiles in-process without a pool."""
    try:
        current = int(current)
    except Exception:  # noqa: BLE001
        return None
    if current <= 1 or available_mib is None:
        return None
    room = int(available_mib) - max(0, int(pending_mib)) - max(0, int(reserve_mib))
    fit = max(1, room // max(1, int(worker_mib)))
    return fit if fit < current else None


def pin_room_reserve_mib(
    *,
    available_mib: Optional[int],
    largest_pending_mib: int,
    pin_reserve_mib: Optional[int],
    host_reserve_mib: int,
) -> int:
    reserve = max(0, int(host_reserve_mib))
    if available_mib is None or pin_reserve_mib is None or int(largest_pending_mib) <= 0:
        return reserve
    if int(available_mib) - int(largest_pending_mib) - int(pin_reserve_mib) < 0:
        return reserve
    return max(reserve, int(pin_reserve_mib))


def _pin_gate_reserve_mib(device: Any = None) -> Optional[int]:
    try:
        from . import diffusion_memory as dm
        from .host_pinning import host_pinning_allowed

        if dm._pin_mode() != "auto" or not host_pinning_allowed(device):
            return None
        total = dm._host_ram_capacity_mib()
        if total is None:
            return None
        return (
            max(dm._PIN_RESERVE_MIN_BYTES, int((int(total) << 20) * dm._PIN_RESERVE_FRACTION)) >> 20
        )
    except Exception:  # noqa: BLE001
        return None


def _inductor_default_threads() -> Optional[int]:
    try:
        import torch

        from .diffusion_rocm_compile import _inductor_compile_threads

        found = _inductor_compile_threads(torch._inductor.config)
        return None if found is None else int(found)
    except Exception:  # noqa: BLE001
        return None


def _compile_threads_knob() -> Any:
    try:
        from . import diffusion_compile_config
        return diffusion_compile_config.get_knob("torch._inductor.config", "compile_threads")
    except Exception:  # noqa: BLE001
        return None


def _reset_compile_pool(logger: Any = None, *, rewarm: bool = True) -> bool:
    """AsyncCompile caches its pool, so a new worker count needs a new pool."""
    try:
        from torch._dynamo import convert_frame
        from torch._inductor import async_compile as ac

        AC = ac.AsyncCompile
        has_proc = AC.process_pool.cache_info().currsize > 0
        has_thread = AC.pool.cache_info().currsize > 0
        if not (has_proc or has_thread):
            return False
        lock = getattr(convert_frame, "compile_lock", None)
        if lock is None or not lock.acquire(False):
            if logger is not None:
                logger.debug("video.host_ram: compile running, its worker pool keeps its size")
            return False
        try:
            if has_proc:
                ac.shutdown_compile_workers()
                AC.process_pool.cache_clear()
                AC._ready_future = None
            if has_thread:
                AC.pool().shutdown(wait = False)
                AC.pool.cache_clear()
        finally:
            lock.release()
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.debug("video.host_ram: compile pool reset skipped (%s)", exc)
        return False
    if logger is not None:
        logger.info(
            "video.host_ram: Inductor compile worker pool restarted at the new worker count"
        )
    try:
        import threading

        from . import diffusion_bg_compile as bg

        warmed, bg._POOL_WARMED = bg._POOL_WARMED, False
        if rewarm and warmed:
            threading.Thread(
                target = bg.warm_compile_pool,
                args = (logger,),
                name = "unsloth-video-compile-rewarm",
                daemon = True,
            ).start()
    except Exception:  # noqa: BLE001
        pass
    return True


def lift_compile_worker_cap(logger: Any = None) -> bool:
    """Call once the video model that set the cap is gone; a later image load never re-judges it."""
    global _capped_to
    try:
        if _capped_to is None:
            return False
        from . import diffusion_compile_config

        before = _compile_threads_knob()
        diffusion_compile_config.set_knob(
            "torch._inductor.config", "compile_threads", _original_threads
        )
        _capped_to = None
        if _compile_threads_knob() != before:
            _reset_compile_pool(logger, rewarm = False)
        return True
    except Exception:  # noqa: BLE001
        return False


def cap_compile_workers(
    pipe: Any,
    logger: Any = None,
    device: Any = None,
) -> Optional[int]:
    before = _compile_threads_knob()
    cap = _cap_compile_workers(pipe, logger, device)
    try:
        if _compile_threads_knob() != before:
            _reset_compile_pool(logger)
    except Exception:  # noqa: BLE001
        pass
    return cap


def _cap_compile_workers(
    pipe: Any,
    logger: Any = None,
    device: Any = None,
) -> Optional[int]:
    global _capped_to, _original_threads
    try:
        from . import diffusion_compile_config
        from . import diffusion_small_host as small_host

        if _capped_to is not None:
            diffusion_compile_config.set_knob(
                "torch._inductor.config", "compile_threads", _original_threads
            )
            _capped_to = None
        if _env_off(COMPILE_POOL_HOST_RAM_ENV):
            return None
        if (os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") or "").strip():
            return None
        current = _inductor_default_threads()
        total, available = small_host.host_ram_mib()
        components = getattr(pipe, "components", None)
        # Pinning an anonymous weight frees its pageable copy, so only mapped weights are still to come.
        mods = components if isinstance(components, dict) else {}
        pending = mapped_host_mib(mods)
        reserve = small_host.host_reserve_mib(total)
        if pending > 0 and not _env_off(COMPILE_POOL_PIN_ROOM_ENV):
            largest = max((mapped_host_mib({k: v}) for k, v in mods.items()), default = 0)
            reserve = pin_room_reserve_mib(
                available_mib = available,
                largest_pending_mib = largest,
                pin_reserve_mib = _pin_gate_reserve_mib(device),
                host_reserve_mib = reserve,
            )
        cap = compile_workers_for_host(
            current,
            available_mib = available,
            pending_mib = pending,
            reserve_mib = reserve,
        )
        if cap is None:
            return None
        _original_threads = diffusion_compile_config.get_knob(
            "torch._inductor.config", "compile_threads"
        )
        diffusion_compile_config.set_knob("torch._inductor.config", "compile_threads", int(cap))
        _capped_to = int(cap)
        if logger is not None:
            logger.info(
                "video.host_ram: %d Inductor compile worker(s) instead of %d (~%d MiB each): %s MiB available "
                "host RAM, %d MiB of mapped host weights still to pin, %d MiB reserve (%s=0 keeps %d)",
                cap,
                current,
                COMPILE_WORKER_MIB,
                available,
                pending,
                reserve,
                COMPILE_POOL_HOST_RAM_ENV,
                current,
            )
        return int(cap)
    except Exception as exc:  # noqa: BLE001 - sizing only: Inductor's count, as before
        if logger is not None:
            logger.debug("video.host_ram: compile worker cap skipped (%s)", exc)
        return None
