# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host RAM a video load leaves for its first render: the host weights its first onloads pin and Inductor's compile
workers. On Wan 2.2 5B (int8, whole-module offload, 16 GB card) the pins, the pageable copies they replaced (kept by
glibc until the render's end trim) and 32 compile workers stacked to ~35 GiB of anonymous + pinned memory through the
first render, so a 32 GB host swaps. The workers are sized here to what the pins leave; the pin path trims its heap.

``UNSLOTH_VIDEO_COMPILE_POOL_HOST_RAM=0`` keeps Inductor's own compile worker count.

When the largest mapped component would pass the pin gate with no workers alive, the workers are sized with the
gate's reserve so they cannot leave that pin short (a pageable text encoder re-reads GiBs per new prompt).
``UNSLOTH_VIDEO_COMPILE_POOL_PIN_ROOM=0`` sizes with the host reserve only.
"""

from __future__ import annotations

import os
from typing import Any, Optional

COMPILE_POOL_HOST_RAM_ENV = "UNSLOTH_VIDEO_COMPILE_POOL_HOST_RAM"
COMPILE_POOL_PIN_ROOM_ENV = "UNSLOTH_VIDEO_COMPILE_POOL_PIN_ROOM"
# RssAnon of one Inductor compile worker (a fresh interpreter importing torch + Triton): 32 workers held 12 GiB on a
# 192-CPU host (torch 2.13), ~375 MiB each; rounded up.
COMPILE_WORKER_MIB = 400
_MIB = 1 << 20
_capped_to: Optional[int] = None
# Inductor's compile_threads before the first cap (None = decided at its first compile), restored when a load fits.
_original_threads: Any = None


def _env_off(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")


def _file_mapped_ranges() -> list:
    """Sorted (start, end) of this process's regular-file mappings (mmapped checkpoints); [] off Linux."""
    out = []
    try:
        with open("/proc/self/maps", "r", encoding = "utf-8", errors = "replace") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                path = parts[5].strip()
                # pinned chunks map /dev/nvidia* or /dev/zero; memfd / SysV segments are shared memory, not a file
                if not path.startswith("/") or path.startswith(("/dev/", "/memfd:", "/SYSV")):
                    continue
                start, end = parts[0].split("-", 1)
                out.append((int(start, 16), int(end, 16)))
    except Exception:  # noqa: BLE001 - not Linux, or no procfs
        return []
    out.sort()
    return out


def mapped_host_mib(modules: Any) -> int:
    """MiB of ``modules``' host weights read from a file mapping (a checkpoint mmap): page cache the dense load
    needs beside it that ``MemAvailable`` still counts as free. Weights already in anonymous memory are 0 here (the
    available reading has them); each storage once; 0 off Linux."""
    import bisect

    ranges = _file_mapped_ranges()
    if not ranges:
        return 0
    starts = [r[0] for r in ranges]
    seen: set = set()
    total = 0
    values = modules.values() if isinstance(modules, dict) else (modules or ())
    for module in values:
        try:
            tensors = list(module.parameters()) + list(module.buffers())
        except Exception:  # noqa: BLE001 - a path, a config, None
            continue
        for tensor in tensors:
            for storage in _host_storages(tensor):
                try:
                    ptr = storage.data_ptr()
                    if not ptr or ptr in seen:
                        continue
                    seen.add(ptr)
                    i = bisect.bisect_right(starts, ptr) - 1
                    if i >= 0 and ptr < ranges[i][1]:
                        total += int(storage.nbytes())
                except Exception:  # noqa: BLE001
                    continue
    return total // _MIB


def _host_storages(tensor: Any, depth: int = 0) -> list:
    """CPU storages behind ``tensor``. A traceable subclass (torchao int8 / fp8 weights) has no storage of its own:
    its packed inner tensors hold the mapped bytes."""
    flatten = getattr(type(tensor), "__tensor_flatten__", None)
    if flatten is not None and depth < 4:
        try:
            names, _ctx = tensor.__tensor_flatten__()
            inner = [getattr(tensor, name, None) for name in names]
            if inner:
                return [s for t in inner if t is not None for s in _host_storages(t, depth + 1)]
        except Exception:  # noqa: BLE001 - its own storage below
            pass
    try:
        if tensor.device.type != "cpu":
            return []
        return [tensor.untyped_storage()]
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
    """Compile workers that fit beside the pins still to come and the reserve, when fewer than ``current``; None keeps
    Inductor's count (it fits, or the host or the count is unreadable). 1 = compile in-process, no pool."""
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
    """The pin gate's reserve when the largest pending pin fits beside it with no workers alive, else the host one."""
    reserve = max(0, int(host_reserve_mib))
    if available_mib is None or pin_reserve_mib is None or int(largest_pending_mib) <= 0:
        return reserve
    if int(available_mib) - int(largest_pending_mib) - int(pin_reserve_mib) < 0:
        return reserve
    return max(reserve, int(pin_reserve_mib))


def _pin_gate_reserve_mib(device: Any = None) -> Optional[int]:
    """The auto pin gate's reserve (``_pin_host_weights``); None when pins are off, forced, not allowed on the load's
    ``device`` (integrated GPU), or unreadable."""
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
    """Shut down Inductor's cached compile worker pool after its worker count changed: ``AsyncCompile`` builds its
    pool once (``lru_cache``) at the count of that moment, so a new count only reaches a pool started after it. Only
    while no compile runs (dynamo's compile lock free); the next compile, or the re-warm, starts the pool at the new
    count. Never raises; True when a pool was shut down."""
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
    except Exception as exc:  # noqa: BLE001 - the pool keeps its size, as before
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

        # The next warm-up (this load's, or a later image load's deferred prewarm) starts it at the new count.
        warmed, bg._POOL_WARMED = bg._POOL_WARMED, False
        if rewarm and warmed:
            threading.Thread(
                target = bg.warm_compile_pool,
                args = (logger,),
                name = "unsloth-video-compile-rewarm",
                daemon = True,
            ).start()
    except Exception:  # noqa: BLE001 - the first compile starts it inline
        pass
    return True


def lift_compile_worker_cap(logger: Any = None) -> bool:
    """Inductor's own worker count again once the video model that set a cap is gone, so a later load (an image
    model, which never re-judges it) does not compile with the cap; a pool at the capped count is shut down and not
    re-warmed (nothing is loaded). Never raises; True when a cap was lifted."""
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
    """Cap Inductor's compile workers to the host RAM the loaded pipeline leaves (after its pins); returns the cap
    set, or None when Inductor's count fits (a cap an earlier load set is lifted then). A worker pool an earlier
    compile started at another count is restarted at the new one. ``device``: the load's GPU, whose pin policy
    prices the pins still to come. Never raises."""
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
            # Inductor's own count again before it is re-judged, or kept when the cap is switched off.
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
        # A pin of a mapped weight adds a pinned copy the page cache did not count; one of an anonymous weight frees
        # the pageable copy it replaces (trimmed after the pin), so only the mapped ones are still to come.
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
