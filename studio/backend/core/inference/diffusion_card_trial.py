# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One card or two for a denoiser step: both ways are timed once per load and size, and the faster one stays."""

from __future__ import annotations

import math
import time
from typing import Any, Hashable, Optional

# Two cards must take at most this share of one card's step.
MARGIN = 0.95
# Sharing pays more the more work a step has: a size up to this much above a lost one is not tried.
NEAR = 1.25

clock = time.perf_counter


def near(work: float) -> int:
    """One number for all sizes within ``NEAR`` of each other: prompts of other lengths share an answer."""
    return round(math.log(work, NEAR)) if work and work > 0 else 0


def applies(card: Any) -> bool:
    return getattr(card, "type", None) == "cuda"


def finished(card: Any) -> float:
    """The time once everything queued on ``card`` has run."""
    if getattr(card, "type", None) == "cuda":
        from .diffusion_cuda_graph import synchronize_outside_capture
        synchronize_outside_capture(card)
    return clock()


class _Size:
    """Seconds per unit of work."""

    def __init__(self) -> None:
        self.work = 1.0
        self.whole: Optional[float] = None
        self.shared: Optional[float] = None
        self.last: Optional[float] = None


class StepTrial:
    """The step seconds of one load. ``key``: a size (see ``near``), the number of pictures included."""

    def __init__(self) -> None:
        self._sizes: dict = {}
        self.lost_work = 0.0

    def _size(self, key: Hashable) -> _Size:
        return self._sizes.setdefault(key, _Size())

    def whole_s(
        self,
        key: Hashable,
        work: float = 1.0,
    ) -> Optional[float]:
        whole = self._size(key).whole
        return None if whole is None else whole * work

    def wins(self, key: Hashable) -> Optional[bool]:
        """None until both ways were timed."""
        size = self._size(key)
        if size.whole is None or size.shared is None:
            return None
        return size.shared <= MARGIN * size.whole

    def speeds(self, key: Hashable) -> str:
        size = self._size(key)
        one, two = size.whole * size.work, size.shared * size.work
        return f"{one:.2f} s a step on one card, {two:.2f} s on two"

    def refusal(
        self,
        key: Hashable,
        work: float = 0.0,
    ) -> Optional[str]:
        """``work``: rows or tokens of a step."""
        wins = self.wins(key)
        if wins is False:
            return f"one card is faster: {self.speeds(key)}"
        if wins is None and 0 < work <= NEAR * self.lost_work:
            return "one card was faster at a similar size"
        return None

    def share_next(self, key: Hashable) -> bool:
        return self._size(key).whole is not None and self.wins(key) is not False

    def note_whole(
        self,
        key: Hashable,
        seconds: float,
        work: float = 1.0,
    ) -> None:
        size = self._size(key)
        if size.whole is None and seconds > 0:
            size.whole = seconds / work

    def note_shared(
        self,
        key: Hashable,
        seconds: float,
        work: float = 1.0,
    ) -> None:
        size = self._size(key)
        first = size.shared is None
        size.work, seconds = work, seconds / work
        # Later steps keep the answer honest; a single slow one does not change it.
        size.shared = seconds if first else min(seconds, size.last)
        size.last = seconds
        if first and self.wins(key) is False:
            self.lost_work = max(self.lost_work, float(work))
