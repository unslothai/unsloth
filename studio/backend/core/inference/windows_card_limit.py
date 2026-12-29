# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows and WSL2 put what an NVIDIA card cannot hold into system memory instead of failing the allocation.
PyTorch returns its unused cache only after a failed allocation, so there it needs a limit to fail at."""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Optional

LIMIT_ENV = "UNSLOTH_DIFFUSION_CARD_LIMIT"
# CUDA's free reading keeps over 1 GB of the card for itself; this is for small driver buffers of a picture.
MARGIN_BYTES = 64 << 20
_LOCK = threading.RLock()  # a finalizer may return a range while this thread holds it
# card -> bytes that PyTorch and the stable re-pin ranges may hold together
_SHARE: dict[int, int] = {}
# (card, kind of picture) -> the share it ran out at: it is not tried there again
_TOO_LARGE: dict[tuple, int] = {}
MORE_ROOM_BYTES = 256 << 20


def _card(device: Any) -> Optional[int]:
    """Index of a discrete NVIDIA card whose driver spills; None elsewhere."""
    from .video_stream_residency import oversubscribing_host

    if device is None or not oversubscribing_host():
        return None
    if os.environ.get(LIMIT_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    import torch

    from .host_pinning import device_integrated_status
    from .rocm_bf16 import is_rocm_torch

    dev = torch.device(device)
    if dev.type != "cuda" or is_rocm_torch(torch) or device_integrated_status(dev) is True:
        return None
    return torch.cuda.current_device() if dev.index is None else int(dev.index)


def applies(device: Any = "cuda") -> bool:
    try:
        return _card(device) is not None
    except Exception:  # noqa: BLE001 - unreadable: plan as before
        return False


def _mapped(index: int) -> int:
    arena = sys.modules.get(f"{__package__}.diffusion_stable_arena")
    return 0 if arena is None else int(arena.mapped_bytes(index))


def _apply(index: int, share: int) -> None:
    """PyTorch does not count the re-pin ranges, so its part of the share is what they leave."""
    import torch

    total = int(torch.cuda.get_device_properties(index).total_memory)
    limit = max(int(torch.cuda.memory_reserved(index)), share - _mapped(index))
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), index)


def hold(
    state: Any,
    logger: Any = None,
    picture: Any = None,
) -> Optional[int]:
    """After a load and before each picture: other programs come and go. Returns the share in bytes."""
    try:
        from .rocm_card_room import _state_device

        index = _card(_state_device(state))
        if index is None:
            return None
        import torch
        from utils.hardware import trusted_mem_get_info

        def share() -> int:
            free, total = trusted_mem_get_info(index)
            held = int(torch.cuda.memory_reserved(index)) + _mapped(index)
            return min(int(total), held + int(free)) - MARGIN_BYTES

        with _LOCK:
            found = share()
            if int(torch.cuda.memory_reserved(index)) + _mapped(index) > found:
                torch.cuda.empty_cache()
                found = share()
            ran_out = _TOO_LARGE.get((index, picture))
            if ran_out is not None and found < ran_out + MORE_ROOM_BYTES:
                lift(index)
                return None
            _apply(index, found)
            first, _SHARE[index] = index not in _SHARE, found
        if first and logger is not None:
            logger.info(
                "diffusion.card_limit: PyTorch may hold %d MiB of the card, then it returns its cache first",
                found >> 20,
            )
        return found
    except Exception as exc:  # noqa: BLE001 - no limit, as before
        (logger or logging.getLogger(__name__)).debug("diffusion.card_limit: not set (%s)", exc)
        return None


def has_room(index: int, nbytes: int) -> bool:
    """For a re-pin range, which PyTorch's limit does not see. True without a limit."""
    try:
        with _LOCK:
            share = _SHARE.get(index)
            if share is None:
                return True
            import torch

            return int(torch.cuda.memory_reserved(index)) + _mapped(index) + int(nbytes) <= share
    except Exception:  # noqa: BLE001 - unreadable: map it, as before
        return True


def mapped_changed(index: int) -> None:
    """A re-pin range was mapped or returned."""
    try:
        with _LOCK:
            share = _SHARE.get(index)
            if share is not None:
                _apply(index, share)
    except Exception as exc:  # noqa: BLE001 - the next picture sets it again
        logging.getLogger(__name__).debug("diffusion.card_limit: not followed (%s)", exc)


def lift(index: Optional[int] = None) -> bool:
    """True when a limit was set. The next picture sets a new one."""
    with _LOCK:
        if index is None:
            _TOO_LARGE.clear()
        cards = [i for i in _SHARE if index is None or i == index]
        for card in cards:
            _SHARE.pop(card, None)
            try:
                import torch
                torch.cuda.set_per_process_memory_fraction(1.0, card)
            except Exception as exc:  # noqa: BLE001 - teardown is best effort
                logging.getLogger(__name__).debug("diffusion.card_limit: not lifted (%s)", exc)
    return bool(cards)


def give_up(state: Any, picture: Any = None) -> bool:
    """A picture that no smaller step could fit: once more with system memory, slow but finished."""
    if not _SHARE:
        return False
    try:
        from .rocm_card_room import _state_device
        index = _card(_state_device(state))
    except Exception:  # noqa: BLE001 - no retry
        return False
    if index is None:
        return False
    with _LOCK:
        if index in _SHARE:
            _TOO_LARGE[(index, picture)] = _SHARE[index]
        return lift(index)
