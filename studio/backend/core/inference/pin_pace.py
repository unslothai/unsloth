# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request waits for weights that still page-lock only while that ends soon.

Page-locking ran at 30 to 40 MiB/s on a PC with fragmented RAM (1.3 GiB/s without): a clip waited 17 minutes for
11 GiB. Drawing from ordinary RAM costs seconds, so the pass pauses for the render and goes on after it.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from collections import deque
from typing import Callable, Iterator, Optional

# Seconds a request may wait for weights that still page-lock; "0" waits for all of them.
PIN_WAIT_ENV = "UNSLOTH_DIFFUSION_PIN_WAIT_S"
WAIT_S = 15.0
# Below this a rate says nothing: the first copies share the disk and the CPU with the end of the load.
_MEASURE_S = 3.0
_WINDOW_S = 5.0


def wait_limit_s() -> Optional[float]:
    text = (os.environ.get(PIN_WAIT_ENV) or "").strip().lower()
    if text in ("off", "false", "no"):
        return None
    try:
        limit = float(text or WAIT_S)
    except ValueError:
        return WAIT_S
    return limit if 0 < limit < math.inf else None


class PinPace:
    """How fast one pass page-locks, and the gate that holds it while a render runs."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.owed: Optional[int] = None
        self.done = 0
        self._count = threading.Lock()
        # Held while weights change places, so none does once ``pause`` returned.
        self.swap = threading.Lock()
        self._open = threading.Event()
        self._open.set()
        self._since: Optional[float] = None
        self._notes: deque = deque(maxlen = 4096)
        self._busy: dict[object, int] = {}

    @property
    def paused(self) -> bool:
        return not self._open.is_set()

    def begin(self, owed: int) -> None:
        self.owed = int(owed)
        self._since = self.clock()

    def note(self, nbytes: int) -> None:
        with self._count:
            self.done += int(nbytes)
        self._notes.append((self.clock(), int(nbytes)))

    @contextlib.contextmanager
    def copying(self, nbytes: int) -> Iterator[None]:
        """One tensor's copy: waits at the gate first, and counts as copied from its start (one can take seconds)."""
        self._open.wait()
        key = object()
        self._busy[key] = int(nbytes)
        try:
            yield
        finally:
            self._busy.pop(key, None)
            self.note(nbytes)

    @contextlib.contextmanager
    def swapping(self) -> Iterator[None]:
        while True:
            self._open.wait()
            with self.swap:
                if self._open.is_set():
                    yield
                    return

    def rate(self) -> Optional[float]:
        """Bytes per second of the last seconds; None until the pass ran long enough to tell."""
        if self._since is None or self.paused:
            return None
        now = self.clock()
        ran = now - self._since
        if ran < _MEASURE_S:
            return None
        span = min(ran, _WINDOW_S)
        recent = sum(n for at, n in tuple(self._notes) if at >= now - span)
        return (recent + sum(tuple(self._busy.values()))) / span

    def left_bytes(self) -> int:
        return max(0, int(self.owed or 0) - self.done)

    def rest_s(self) -> Optional[float]:
        if self.owed is None:
            return None
        rate, left = self.rate(), self.left_bytes()
        if rate is None or not left:
            return None if rate is None else 0.0
        return left / rate if rate > 0 else math.inf

    def too_long(self, waited: float, limit: Optional[float]) -> bool:
        if limit is None:
            return False
        rest = self.rest_s()
        if rest is None:
            return waited > limit
        return rest > limit or waited + rest > 1.5 * limit

    def pause(self) -> None:
        with self.swap:
            self._open.clear()

    def resume(self) -> None:
        if self.paused:
            self._notes.clear()
            if self._since is not None:
                self._since = self.clock()
            self._open.set()


class PinStop:
    """The ``stop`` of a pin that runs inside a request: True once the rest would take too long."""

    def __init__(
        self,
        owed: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pace = PinPace(clock)
        self.pace.begin(owed)
        self.limit = wait_limit_s()
        self.slow = False
        self._began = self._looked = clock()

    def note(self, nbytes: int) -> None:
        self.pace.note(nbytes)

    def __call__(self) -> bool:
        now = self.pace.clock()
        if not self.slow and now - self._looked >= 0.25:
            self._looked = now
            self.slow = self.pace.too_long(now - self._began, self.limit)
        return self.slow
