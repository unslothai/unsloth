# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One card or two for a denoiser step: both ways are timed once per load and size, and the faster one stays."""

from __future__ import annotations

import time
from typing import Any, Hashable, Optional

# Two cards must take at most this share of one card's step.
MARGIN = 0.95
# Sharing pays more the more work a step has: a size up to this much above a lost one is not tried.
NEAR = 1.25

clock = time.perf_counter


def applies(card: Any) -> bool:
    return getattr(card, "type", None) == "cuda"


def finished(card: Any) -> float:
    """The time once everything queued on ``card`` has run."""
    if getattr(card, "type", None) == "cuda":
        import torch
        torch.cuda.synchronize(card)
    return clock()


class _Size:
    def __init__(self) -> None:
        self.whole: Optional[float] = None
        self.shared: Optional[float] = None
        self.last: Optional[float] = None


class StepTrial:
    """The step seconds of one load. ``key``: everything that sets a step's work, the number of pictures included."""

    def __init__(self) -> None:
        self._sizes: dict = {}
        self.lost_work = 0.0

    def _size(self, key: Hashable) -> _Size:
        return self._sizes.setdefault(key, _Size())

    def whole_s(self, key: Hashable) -> Optional[float]:
        return self._size(key).whole

    def wins(self, key: Hashable) -> Optional[bool]:
        """None until both ways were timed."""
        size = self._size(key)
        if size.whole is None or size.shared is None:
            return None
        return size.shared <= MARGIN * size.whole

    def speeds(self, key: Hashable) -> str:
        size = self._size(key)
        return f"{size.whole:.2f} s a step on one card, {size.shared:.2f} s on two"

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

    def note_whole(self, key: Hashable, seconds: float) -> None:
        size = self._size(key)
        if size.whole is None and seconds > 0:
            size.whole = float(seconds)

    def note_shared(
        self,
        key: Hashable,
        seconds: float,
        work: float = 0.0,
    ) -> None:
        size = self._size(key)
        first = size.shared is None
        # Later steps keep the answer honest; a single slow one does not change it.
        size.shared = float(seconds) if first else min(float(seconds), size.last)
        size.last = float(seconds)
        if first and self.wins(key) is False:
            self.lost_work = max(self.lost_work, float(work))
