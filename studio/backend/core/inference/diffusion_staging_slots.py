# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Streamed weights that RAM could not lock cross a few reused page-locked slots on their way to the card."""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections import deque
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

# "0": each such weight gets a page-locked copy of its own, which torch rounds up to a power of two and keeps.
STAGING_SLOTS_ENV = "UNSLOTH_DIFFUSION_STAGING_SLOTS"
SLOT_BYTES = 32 << 20
# These many (512 MiB) may always be made inside the window; more only while the PC has RAM to spare.
MIN_SLOTS = 16
# Smaller weights keep pin_memory(): one slot each would waste more than the rounding.
SMALLEST_BYTES = 1 << 20
_SPARE_READING_S = 1.0


def staging_slots_enabled() -> bool:
    return (os.environ.get(STAGING_SLOTS_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _page_locked(size: int) -> Any:
    import torch
    return torch.empty(size, dtype = torch.uint8, pin_memory = True)


class StagingSlots:
    """Waits for the oldest copy only when no slot is free and RAM is short, or ``window`` is under way."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._free: list = []
        self._busy: deque = deque()  # (slot, event of its copy to the card)
        self.count = 0
        self.waits = 0
        self._spare = (float("-inf"), False)

    def _ram_to_spare(self) -> bool:
        at, spare = self._spare
        if time.monotonic() - at >= _SPARE_READING_S:
            from .diffusion_memory import _pin_budget_mib
            spare = bool(_pin_budget_mib())
            self._spare = (time.monotonic(), spare)
        return spare

    def _take(self, window: int) -> Optional[Any]:
        while self._busy and self._busy[0][1].query():
            self._free.append(self._busy.popleft()[0])
        if self._free:
            return self._free.pop()
        inside = max(1, window // SLOT_BYTES)
        if self.count < min(MIN_SLOTS, inside) or (self.count < inside and self._ram_to_spare()):
            try:
                slot = _page_locked(SLOT_BYTES)
                self.count += 1
                return slot
            except RuntimeError as exc:
                from .diffusion_memory import pin_refused
                if not pin_refused(exc):
                    raise
        if not self._busy:
            return None
        slot, event = self._busy.popleft()
        event.synchronize()
        self.waits += 1
        return slot

    def upload(self, src: Any, device: Any, stream: Any, window: int) -> Any:
        """``src`` on ``device``, copied on ``stream``, which is current."""
        import torch

        out = torch.empty(src.shape, dtype = src.dtype, device = device)
        host, card = src.reshape(-1).view(torch.uint8), out.reshape(-1).view(torch.uint8)
        with self._lock:
            for at in range(0, host.numel(), SLOT_BYTES):
                part = host[at : at + SLOT_BYTES]
                slot = self._take(window)
                if slot is None:  # nothing can be locked here
                    card[at:].copy_(host[at:])
                    break
                try:
                    slot[: part.numel()].copy_(part)
                    card[at : at + part.numel()].copy_(slot[: part.numel()], non_blocking = True)
                    event = torch.cuda.Event()
                    event.record(stream)
                except BaseException:
                    self.count -= 1  # let it go: a copy may still read it
                    raise
                self._busy.append((slot, event))
        return out


_SHARED: list = [None]


def shared_slots() -> StagingSlots:
    """One set for every streamed model; it goes with the last prefetcher that holds it."""
    slots = _SHARED[0]() if _SHARED[0] is not None else None
    if slots is None:
        slots = StagingSlots()
        _SHARED[0] = weakref.ref(slots)
        logger.info(
            "diffusion.memory: streamed weights in ordinary RAM reach the card through page-locked slots of %d MiB",
            SLOT_BYTES >> 20,
        )
    return slots


def takes(src: Any) -> bool:
    """A plain weight in ordinary RAM, large enough and in one piece."""
    import torch
    return (
        type(src) in (torch.Tensor, torch.nn.Parameter)
        and src.numel() * src.element_size() >= SMALLEST_BYTES
        and src.device.type == "cpu"
        and src.layout == torch.strided
        and src.is_contiguous()
        and not src.is_complex()
        and not src.is_pinned()
    )
