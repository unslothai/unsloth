# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: PyTorch leaves room on the card for the kernels a render loads. Ryzen AI PCs with an offloaded
image model: it leaves RAM for the system (``shared_ram_room``).

hipBLASLt, Triton and MIOpen load each kernel onto the card at its first use, outside PyTorch: about 390 MiB at Krea-2's
first picture on an R9700, 70 MiB at its third, which turns on TF32 and the compiled blocks. PyTorch keeps freed memory
in its cache and gives nothing back for them, and on a card full to the last MiB hipBLASLt ends the process
(``Hip error: 'out of memory'``). At its limit PyTorch gives the cache back and tries once more, then the allocation
fails, as on a full card."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from typing import Any, Iterator, Optional

# "0": PyTorch may fill the card, as before.
ROOM_ENV = "UNSLOTH_ROCM_CARD_ROOM"
NEW_KERNELS_MIB = 768
# A load's renders that leave room. Krea-2 on an R9700: kernels came at pictures 1, 2 and 3 (205, 187 and 62 MiB; the
# third turns on the deferred speed profile), none at 4 to 15 with new sizes, more steps and a long prompt.
_FIRST_RENDERS = 4
_DONE_ATTR = "_unsloth_card_room_done"
_LOCK = threading.Lock()
# card -> [renders inside, limit still set, lifted for a clip's decode, the limit]
_LIMITED: dict[int, list] = {}
# Pictures inside ``shared_ram_room`` with its limit set.
_RAM_LIMITED: list = []
# The driver counts memory PyTorch gave back as used for about 10 ms more (R9700, up to 8 GB at once): a limit from such
# a reading refuses requests on a card with room. So a jump over the last settled reading is read again until it falls.
_OUTSIDE: dict[int, int] = {}  # card -> bytes in use outside this PyTorch, last settled reading
_JUMP = 128 << 20
_SETTLE_S = 0.2
# A clip waits at most this long after this module's own empty_cache: its size check reads the card next, and on an
# RX 9060 XT it refused LTX-2.5's second clip while that memory still counted as used.
_GIVEN_BACK_S = 1.0
# LTX-2.5's first clip loads far more than the room above before its decode: 1,022 MiB on an RX 9060 XT 16 GB, the
# prompt encoder's process included. The decode adds 18 to 36 MiB, and its largest request needs about 14,750 MiB there.
DECODE_ROOM_MIB = 192


def _off() -> bool:
    return os.environ.get(ROOM_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _card(device: Any) -> Optional[int]:
    """``discrete_rocm_card`` unless the room is switched off."""
    if _off():
        return None
    return discrete_rocm_card(device)


def discrete_rocm_card(device: Any) -> Optional[int]:
    """The index of a card known to be a discrete ROCm one, else None. Not on Windows and WSL2: a full card spills to
    system memory there, and a limit older PyTorch cannot take off again would end that."""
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
    """Bytes of the card in use outside this PyTorch: kernels, HIP itself, other programs."""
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


def _set(
    index: int,
    room: int,
    clip: bool = False,
) -> bool:
    """PyTorch may hold the card less ``room`` and less what others use. False: a limit set elsewhere stays."""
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
    """A render ran out of memory: PyTorch gets the whole card until it ends. True when that is new, so one more try is
    worth it before a slower route."""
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
    """Bytes the driver reports free that a limit set here keeps from PyTorch; 0 without one. A tile size or a batch
    picked from free memory alone does not fit the limit. More than what is free when PyTorch holds more than the
    limit: its unused cache, which callers count as free, is then not all usable."""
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
    """``torch.cuda.mem_get_info`` for a choice that depends on free memory: ``free`` within the limit."""
    import torch

    free, total = torch.cuda.mem_get_info(device)
    return free - over_limit_bytes(device), total


def _follow(index: int, entry: list) -> None:
    """Lower the limit to what others on the card leave now, less the decode's room. Never raises it."""
    import torch
    from utils.hardware import trusted_mem_get_info

    total = int(trusted_mem_get_info(index)[1])
    left = total - _outside(index, _GIVEN_BACK_S) - (DECODE_ROOM_MIB << 20)
    if max(0, left) / total < entry[3]:
        entry[3] = max(0, left) / total
        torch.cuda.set_per_process_memory_fraction(entry[3], index)


def lift_for_decode(state: Any) -> bool:
    """A clip's decode may use the whole card. Over the limit an allocation fails, and PyTorch's MIOpen convolution then
    silently takes a slower solution. A load's first clip keeps a limit, its decode loads kernels: lowered to what the
    clip's own kernels left, because a kernel that finds no room ends the server. The next clip is limited again."""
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
    """Around work that loads kernels. Other devices: nothing."""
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


def _done(state: Any) -> dict:
    """This load's finished renders, the LoRAs of the last one, and whether one needed the whole card."""
    new = {"renders": 0, "loras": (), "whole": False}
    try:
        return state.pipe.__dict__.setdefault(_DONE_ATTR, new)
    except Exception:  # noqa: BLE001 - not kept: as if first
        return new


def _state_device(state: Any) -> Any:
    """The model's device: ``state.device`` has no index, and a pooled thread may still be on another card."""
    device = getattr(state, "device", None)
    placed = getattr(state, "placed_ordinal", None)
    if placed is None:
        placed = getattr(state, "gpu_ordinal", None)
    return f"cuda:{placed}" if placed is not None and str(device) == "cuda" else device


def _state_card(state: Any) -> Optional[int]:
    device = _state_device(state)
    return None if device is None else _card(device)


def ram_is_limited() -> bool:
    return bool(_RAM_LIMITED)


@contextlib.contextmanager
def shared_ram_room(state: Any) -> Iterator[None]:
    """Around one picture of a model that an integrated GPU keeps in the RAM beside its pool (``apu_pool_offload_fits``).
    The pool is RAM too, and PyTorch's cache would fill it: Z-Image-Turbo held 14 GB for a need of 10 GB. At this limit
    PyTorch gives the cache back first, then the decode tiles, instead of the PC swapping."""
    before = index = None
    try:
        if getattr(state, "offload_policy", None) not in (None, "none") and not _off():
            import torch

            from .diffusion_memory import _available_system_memory_mib, system_ram_reserve_mib
            from .host_pinning import rocm_is_integrated

            available = _available_system_memory_mib()
            device = _state_device(state)
            if available is not None and rocm_is_integrated(device):
                index = torch.device(device).index
                index = torch.cuda.current_device() if index is None else index
                room = max(0, available - system_ram_reserve_mib(available)) << 20
                read = getattr(torch.cuda, "get_per_process_memory_fraction", None)
                old = float(read(index)) if callable(read) else 1.0
                total = torch.cuda.get_device_properties(index).total_memory
                limit = (torch.cuda.memory_reserved(index) + room) / int(total)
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
    """Around one picture request or clip: room while a load still brings new kernels (its first renders, and the first
    one with other LoRAs), after that, or once a render needed the whole card, PyTorch may fill it. ``counts`` False:
    a pass inside a picture (Hires fix, Detailer). ``clip``: wait until the driver has an emptied cache back."""
    index = _state_card(state)
    if index is None:
        with shared_ram_room(state):
            yield
        return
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
