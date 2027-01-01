# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""hipBLASLt ends the process (Hip error: 'out of memory') when its kernels find no room on the card."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Iterator, Optional

ROOM_ENV = "UNSLOTH_ROCM_CARD_ROOM"
NEW_KERNELS_MIB = 768
_FIRST_RENDERS = 4
_DONE_ATTR = "_unsloth_card_room_done"
_LOCK = threading.Lock()
# card -> [renders inside, limit still set, lifted for a clip's decode, the limit]
_LIMITED: dict[int, list] = {}
_RAM_LIMITED: list = []
# The driver briefly counts memory PyTorch gave back as used, so jumps are reread.
_OUTSIDE: dict[int, int] = {}  # card -> bytes in use outside this PyTorch, last settled reading
_JUMP = 128 << 20
_SETTLE_S = 0.2
_GIVEN_BACK_S = 1.0
DECODE_ROOM_MIB = 192
_ROCBLAS_HIPBLASLT_ARCHS = frozenset({"gfx1200", "gfx1201"})  # RX 9000
_THREAD = threading.local()  # .cards: where this thread has its library handles


def _off() -> bool:
    return os.environ.get(ROOM_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _card(device: Any) -> Optional[int]:
    """discrete_rocm_card, or None when the room is switched off."""
    if _off():
        return None
    return discrete_rocm_card(device)


def discrete_rocm_card(device: Any) -> Optional[int]:
    """Discrete ROCm card index or None; None on Windows and WSL2, where a full card spills to system memory."""
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if not is_rocm_torch(torch):
            return None
        from .host_pinning import device_integrated_status
        from .video_stream_residency import oversubscribing_host

        dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if dev.type != "cuda" or oversubscribing_host():
            return None
        if device_integrated_status(dev) is not False:
            return None
        return torch.cuda.current_device() if dev.index is None else int(dev.index)
    except Exception:  # noqa: BLE001 - unreadable: render as before
        return None


def _outside(index: int, settle_s: float = _SETTLE_S) -> int:
    import torch
    from utils.hardware import trusted_mem_get_info

    def read() -> int:
        held = int(torch.cuda.memory_reserved(index))
        free, total = trusted_mem_get_info(index)
        return max(0, int(total) - int(free) - held)

    low, known = read(), _OUTSIDE.get(index)
    until = time.monotonic() + settle_s
    while (known is None or low > known + _JUMP) and time.monotonic() < until:
        time.sleep(0.005)
        low = min(low, read())
    _OUTSIDE[index] = low
    return low


def ask_again(
    device: Any, answer: Any, check: Callable[[], Any], refused: Callable[[Any], bool]
) -> Any:
    if not refused(answer) or discrete_rocm_card(device) is None:
        return answer
    until = time.monotonic() + _GIVEN_BACK_S
    while refused(answer) and time.monotonic() < until:
        time.sleep(0.01)
        answer = check()
    return answer


def _set(
    index: int,
    room: int,
    clip: bool = False,
) -> bool:
    import torch
    from utils.hardware import trusted_mem_get_info
    with _LOCK:
        entry = _LIMITED.get(index)
        if entry is not None:
            entry[0] += 1
            return True
        read = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        if callable(read) and float(read(index)) < 1.0:
            return False
        outside = _outside(index)
        free, total = trusted_mem_get_info(index)
        if int(free) < room << 20:
            torch.cuda.empty_cache()
            if clip:
                _outside(index, _GIVEN_BACK_S)
        held = int(torch.cuda.memory_reserved(index))
        fraction = min(1.0, max(held, int(total) - outside - (room << 20)) / int(total))
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        _LIMITED[index] = [1, True, False, fraction]
        return True


def _leave(index: int) -> None:
    import torch
    with _LOCK:
        entry = _LIMITED[index]
        entry[0] -= 1
        if entry[0] <= 0:
            del _LIMITED[index]
            if entry[1]:
                torch.cuda.set_per_process_memory_fraction(1.0, index)


def give_up(device: Any) -> bool:
    """After a render ran out of memory; True means a retry is worth it."""
    if not _LIMITED:
        return False
    index = _card(device)
    with _LOCK:
        entry = _LIMITED.get(index)
        if entry is None or not entry[1]:
            return False
        import torch

        torch.cuda.set_per_process_memory_fraction(1.0, index)
        entry[1] = False
    return True


def over_limit_bytes(device: Any = None) -> int:
    if not _LIMITED:
        return 0
    import torch

    dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device or "cuda")
    if dev.type != "cuda":
        return 0
    index = torch.cuda.current_device() if dev.index is None else dev.index
    entry = _LIMITED.get(index)
    if entry is None or not entry[1]:
        return 0
    free, total = torch.cuda.mem_get_info(device)
    left = int(entry[3] * int(total)) - int(torch.cuda.memory_reserved(index))
    return max(0, int(free) - left)


def mem_get_info(device: Any = None) -> tuple[int, int]:
    from utils.hardware import rocm_windows_apu_own_memory

    from .diffusion_memory import cuda_mem_get_info

    free, total = cuda_mem_get_info(device)
    free -= over_limit_bytes(device)
    own = rocm_windows_apu_own_memory(device)
    return (free, total) if own is None else (min(free, own[0]), own[1])


def _follow(index: int, entry: list) -> None:
    import torch
    from utils.hardware import trusted_mem_get_info

    total = int(trusted_mem_get_info(index)[1])
    left = total - _outside(index, _GIVEN_BACK_S) - (DECODE_ROOM_MIB << 20)
    if max(0, left) / total < entry[3]:
        entry[3] = max(0, left) / total
        torch.cuda.set_per_process_memory_fraction(entry[3], index)


def lift_for_decode(state: Any) -> bool:
    """Lets a decode use the whole card (over the limit MIOpen is slower); a load's first clip keeps a limit."""
    if not _LIMITED:
        return False
    first = not _done(state)["renders"]
    index = _state_card(state)
    with _LOCK:
        entry = _LIMITED.get(index)
        if entry is None or not entry[1]:
            return False
        if first:
            _follow(index, entry)
            return False
        import torch

        torch.cuda.set_per_process_memory_fraction(1.0, index)
        entry[1], entry[2] = False, True
    return True


@contextlib.contextmanager
def card_room(
    device: Any,
    room: int = NEW_KERNELS_MIB,
    logger: Any = None,
    clip: bool = False,
) -> Iterator[None]:
    index = None if device is None else _card(device)
    limited = False
    if index is not None:
        try:
            limited = _set(index, room, clip)
        except Exception as exc:  # noqa: BLE001 - render without it, as before
            (logger or logging.getLogger(__name__)).debug("diffusion.rocm_room: not set (%s)", exc)
    try:
        yield
    finally:
        if limited:
            with contextlib.suppress(Exception):
                _leave(index)


def kernels_fit(state: Any) -> bool:
    """False while other programs leave less than the kernel room: early work there could end the process."""
    try:
        index = _state_card(state)
        if index is None:
            return True
        import torch
        from utils.hardware import trusted_mem_get_info

        room = NEW_KERNELS_MIB << 20
        if int(trusted_mem_get_info(index)[0]) >= room:
            return True
        torch.cuda.empty_cache()
        _outside(index, _GIVEN_BACK_S)
        return int(trusted_mem_get_info(index)[0]) >= room
    except Exception:  # noqa: BLE001 - unreadable: as before
        return True


def _make_handles(index: int, logger: Any = None) -> None:
    """hipBLASLt and rocBLAS each take 25 MiB at a thread's first use, and a card without them ends the process."""
    cards = _THREAD.__dict__.setdefault("cards", set())
    if index in cards:
        return
    cards.add(index)
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        if _device_gfx_arch(torch, index) not in _ROCBLAS_HIPBLASLT_ARCHS:
            return
        with card_room(index, logger = logger), torch.no_grad():
            for dtype in (torch.bfloat16, torch.float64):  # hipBLASLt has no float64: rocBLAS
                one = torch.ones((8, 8), device = f"cuda:{index}", dtype = dtype)
                torch.mm(one, one)
    except Exception as exc:  # noqa: BLE001 - the render makes them, as before
        (logger or logging.getLogger(__name__)).debug("diffusion.rocm_room: no handles (%s)", exc)


def stream_more(
    state: Any,
    mib: int,
    logger: Any = None,
) -> bool:
    """After running out on the whole card too: some layers kept on it stream for the rest of the load."""
    index = _state_card(state)
    if index is None:
        return False
    entry = _LIMITED.get(index)
    if entry is not None and (entry[1] or entry[2]):
        return False
    from .diffusion_memory import release_resident_groups, resident_group_mib

    pipe = getattr(state, "pipe", None)
    before = resident_group_mib(pipe)
    if before <= 0:
        return False
    release_resident_groups(pipe, mib, logger, reason = "a picture that ran out of memory")
    return resident_group_mib(pipe) < before


def _done(state: Any) -> dict:
    new = {"renders": 0, "loras": (), "whole": False}
    try:
        return state.pipe.__dict__.setdefault(_DONE_ATTR, new)
    except Exception:  # noqa: BLE001 - not kept: as if first
        return new


def new_kernels_ahead(pipe: Any) -> None:
    done = getattr(pipe, "__dict__", {}).get(_DONE_ATTR)
    if done is not None:
        done["loras"] = None


def _state_device(state: Any) -> Any:
    """``state.device`` has no index, and a pooled thread may still be on another card."""
    device = getattr(state, "device", None)
    placed = getattr(state, "placed_ordinal", None)
    if placed is None:
        placed = getattr(state, "gpu_ordinal", None)
    return f"cuda:{placed}" if placed is not None and str(device) == "cuda" else device


def _state_card(state: Any) -> Optional[int]:
    device = _state_device(state)
    return None if device is None else _card(device)


def _offloaded_parts_mib(state: Any) -> tuple[int, int]:
    from .diffusion_memory import _storage_nbytes

    pipe = getattr(state, "pipe", None)
    held = largest = 0
    for name in ("transformer", "text_encoder", "text_encoder_2", "vae"):
        module = getattr(pipe, name, None)
        if callable(getattr(module, "parameters", None)):
            sizes = [(sum(_storage_nbytes(p)), p.device.type) for p in module.parameters()]
            held += sum(size for size, device in sizes if device == "cpu")
            largest = max(largest, sum(size for size, _device in sizes))
    return held >> 20, largest >> 20


def _windows_room_mib(state: Any, index: int, available: int) -> Optional[int]:
    if sys.platform != "win32":
        return None
    import torch
    from utils.hardware import rocm_windows_apu_own_free_bytes

    from .diffusion_memory import (
        OFFLOAD_MODEL,
        _available_system_memory_mib,
        _server_ram_mib,
        system_ram_reserve_mib,
        windows_apu_share_mib,
    )

    share = windows_apu_share_mib(index)
    if share is None:
        return 0  # unreadable, so add no room: past the limit Windows ends the process
    if available < system_ram_reserve_mib(available):
        torch.cuda.empty_cache()
        available = _available_system_memory_mib() or available
        share = windows_apu_share_mib(index) or share
    held, largest = _offloaded_parts_mib(state)
    if held:
        # Windows counts RAM for weights still to be read from files as free.
        available -= max(0, held + 1024 - _server_ram_mib())
    reserve = system_ram_reserve_mib(available)
    # Memory that the firmware set aside for the GPU is no RAM: a picture may fill it.
    available += (rocm_windows_apu_own_free_bytes(f"cuda:{index}") or 0) >> 20
    room = available - reserve
    if getattr(state, "offload_policy", None) == OFFLOAD_MODEL:
        # A part goes to the GPU whole, so leave less RAM rather than fail.
        part = largest + 1024 - (torch.cuda.memory_reserved(index) >> 20)
        room = max(room, min(part, available - 3072))
    return max(0, min(room, share[0]))


def ram_is_limited() -> bool:
    return bool(_RAM_LIMITED)


@contextlib.contextmanager
def shared_ram_room(state: Any) -> Iterator[None]:
    before = index = None
    try:
        from utils.hardware import rocm_windows_apu_own_memory

        own = None if _off() else rocm_windows_apu_own_memory(_state_device(state))
        offloaded = getattr(state, "offload_policy", None) not in (None, "none")
        if (offloaded or own is not None) and not _off():
            import torch

            from .diffusion_memory import _available_system_memory_mib, system_ram_reserve_mib
            from .host_pinning import rocm_is_integrated

            available = _available_system_memory_mib()
            device = _state_device(state)
            if available is not None and rocm_is_integrated(device):
                index = torch.device(device).index
                index = torch.cuda.current_device() if index is None else index
                room = own[0] >> 20 if own else _windows_room_mib(state, index, available)
                held = int(torch.cuda.memory_reserved(index))
                if room is None:
                    room = available - system_ram_reserve_mib(available)
                    if room < 0:
                        torch.cuda.empty_cache()
                room <<= 20
                read = getattr(torch.cuda, "get_per_process_memory_fraction", None)
                old = float(read(index)) if callable(read) else 1.0
                total = torch.cuda.get_device_properties(index).total_memory
                limit = max(0, held + room) / int(total)
                torch.cuda.set_per_process_memory_fraction(min(old, limit), index)
                before = old
                _RAM_LIMITED.append(1)
    except Exception as exc:  # noqa: BLE001 - render without it
        logging.getLogger(__name__).debug("diffusion.rocm_room: RAM limit not set (%s)", exc)
    try:
        yield
    finally:
        if before is not None:
            _RAM_LIMITED.pop()
            with contextlib.suppress(Exception):
                torch.cuda.set_per_process_memory_fraction(before, index)


@contextlib.contextmanager
def render_room(
    state: Any,
    loras: Any = None,
    logger: Any = None,
    counts: bool = True,
    clip: bool = False,
) -> Iterator[None]:
    index = _state_card(state)
    if index is None:
        with shared_ram_room(state):
            yield
        return
    _make_handles(index, logger)
    done = _done(state)
    names = tuple(str(entry[0]) for entry in loras or ())
    new = not done["whole"] and (done["renders"] < _FIRST_RENDERS or names != done["loras"])
    with card_room(index if new else None, logger = logger, clip = clip):
        try:
            yield
        finally:
            entry = _LIMITED.get(index)
            if new and entry is not None and not entry[1] and not entry[2]:
                done["whole"] = True
    if counts:  # not after an error or a stop: its kernels may still be missing
        done["renders"] += 1
        done["loras"] = names
