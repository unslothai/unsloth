# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: PyTorch leaves room on the card for the kernels a render loads.

hipBLASLt, Triton and MIOpen load each kernel onto the card at its first use, outside PyTorch: about 390 MiB at Krea-2's
first picture on an R9700, 70 MiB at its third, which turns on TF32 and the compiled blocks. PyTorch keeps freed memory
in its cache and gives nothing back for them, and on a card full to the last MiB hipBLASLt ends the process
(``Hip error: 'out of memory'``). At its limit PyTorch gives the cache back and allocates again, as on a full card."""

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
_LIMITED: dict[int, list] = {}  # card -> [renders inside, limit still set]
# The driver counts memory PyTorch gave back as used for about 10 ms more (R9700, up to 8 GB at once): a limit from such
# a reading refuses requests on a card with room. So a jump over the last settled reading is read again until it falls.
_OUTSIDE: dict[int, int] = {}  # card -> bytes in use outside this PyTorch, last settled reading
_JUMP = 128 << 20
_SETTLE_S = 0.2


def _card(device: Any) -> Optional[int]:
    """The index of a discrete ROCm card, else None."""
    if os.environ.get(ROOM_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import torch

        from .host_pinning import rocm_is_integrated
        from .rocm_bf16 import is_rocm_torch

        dev = torch.device(device)
        if dev.type != "cuda" or not is_rocm_torch(torch) or rocm_is_integrated(dev):
            return None
        return torch.cuda.current_device() if dev.index is None else int(dev.index)
    except Exception:  # noqa: BLE001 - unreadable: render as before
        return None


def _outside(index: int) -> int:
    """Bytes of the card in use outside this PyTorch: kernels, HIP itself, other programs."""
    import torch
    from utils.hardware import trusted_mem_get_info

    def read() -> int:
        held = int(torch.cuda.memory_reserved(index))
        free, total = trusted_mem_get_info(index)
        return max(0, int(total) - int(free) - held)

    low, known = read(), _OUTSIDE.get(index)
    until = time.monotonic() + _SETTLE_S
    while (known is None or low > known + _JUMP) and time.monotonic() < until:
        time.sleep(0.005)
        low = min(low, read())
    _OUTSIDE[index] = low
    return low


def _set(index: int, room: int) -> bool:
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
        held = int(torch.cuda.memory_reserved(index))
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, max(held, int(total) - outside - (room << 20)) / int(total)), index
        )
        _LIMITED[index] = [1, True]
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


@contextlib.contextmanager
def card_room(
    device: Any,
    room: int = NEW_KERNELS_MIB,
    logger: Any = None,
) -> Iterator[None]:
    """Around work that loads kernels. Other devices: nothing."""
    index = None if device is None else _card(device)
    limited = False
    if index is not None:
        try:
            limited = _set(index, room)
        except Exception as exc:  # noqa: BLE001 - render without it, as before
            (logger or logging.getLogger(__name__)).debug("diffusion.rocm_room: not set (%s)", exc)
    try:
        yield
    finally:
        if limited:
            with contextlib.suppress(Exception):
                _leave(index)


def _done(state: Any) -> dict:
    """This load's finished renders and the LoRAs of the last one, kept on its pipeline."""
    try:
        return state.pipe.__dict__.setdefault(_DONE_ATTR, {"renders": 0, "loras": ()})
    except Exception:  # noqa: BLE001 - not kept: as if first
        return {"renders": 0, "loras": ()}


@contextlib.contextmanager
def render_room(
    state: Any,
    loras: Any = None,
    logger: Any = None,
) -> Iterator[None]:
    """Around one picture request or clip: room while a load still brings new kernels (its first renders, and the first
    one with other LoRAs), after that PyTorch may fill the card, as without this module."""
    done = _done(state)
    names = tuple(str(entry[0]) for entry in loras or ())
    new = done["renders"] < _FIRST_RENDERS or names != done["loras"]
    with card_room(getattr(state, "device", None) if new else None, logger = logger):
        yield
    done["renders"] += 1  # not after an error or a stop: its kernels may still be missing
    done["loras"] = names
