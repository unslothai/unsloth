# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""After a sticky CUDA error every CUDA call of this process fails until Studio is started again. An out-of-memory error
of the driver can be one. PyTorch < 2.15 then ends the process when it frees page-locked memory that a stream has used,
so nothing of the lost card is freed any more."""

from __future__ import annotations

import gc
import logging
import sys
import threading
from typing import Any

CARD_LOST_DETAIL = (
    "The graphics driver stopped Studio's work on the card, and the card stays unusable until Studio is started "
    "again. Restart Studio, then try again."
)
_KEPT: list = []
_LOST = threading.Event()


def _fails(torch: Any, index: int) -> bool:
    try:
        with torch.cuda.device(index):
            torch.cuda.is_current_stream_capturing()
    except Exception as exc:  # noqa: BLE001
        # Another thread's graph recording may refuse the question on a healthy card.
        return "errorstreamcapture" not in str(exc).lower()  # cudaError..., hipError...
    return False


def card_lost() -> bool:
    if _LOST.is_set():
        return True
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        if not cuda.is_initialized():
            return False
        cards = [i for i in range(cuda.device_count()) if cuda.memory_reserved(i)]
        # Twice: a call may also report one earlier error that does not stay.
        lost = any(
            _fails(sys.modules["torch"], i) and _fails(sys.modules["torch"], i) for i in cards
        )
    except Exception:  # noqa: BLE001 - no CUDA here
        return False
    if lost and not _LOST.is_set():
        _LOST.set()
        _stop_freeing()
        logging.getLogger(__name__).error("cuda.card_lost: %s", CARD_LOST_DETAIL)
    return lost


def _stop_freeing() -> None:
    gc.freeze()
    c = getattr(sys.modules.get("torch"), "_C", None)
    setter = getattr(c, "_accelerator_setAllocatorSettings", None)
    try:
        # PyTorch 2.12 to 2.14: such a free warns instead of ending the process.
        setter("pinned_free_catch_all:True")
    except Exception:  # noqa: BLE001 - other versions do not know the option
        pass


def keep(*objects: Any) -> None:
    """What still holds memory of the lost card."""
    _KEPT.append(objects)


def refuse_lost_card() -> None:
    if card_lost():
        raise ValueError(CARD_LOST_DETAIL)
