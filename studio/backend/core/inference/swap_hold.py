# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Holds the model gates across several nested requests, so a swap that unloads one model, runs another
and loads the first back is one step for everyone else."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import threading
import time
from typing import Iterable, Optional

_RETRY_S = 0.02

_current: contextvars.ContextVar[Optional["Hold"]] = contextvars.ContextVar(
    "swap_hold", default = None
)


class SwapLock:
    """A ``threading.Lock`` that code running inside a :func:`hold` of it passes straight through."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(
        self,
        blocking: bool = True,
        timeout: float = -1,
    ) -> bool:
        held = _current.get()
        if held is not None and held.enter(self):
            return True
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        held = _current.get()
        if held is None or not held.leave(self):
            self._lock.release()

    def locked(self) -> bool:
        """By someone else: the holder's own nested work never waits on it."""
        held = _current.get()
        return self._lock.locked() and not (held is not None and held.covers(self))

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


class Hold:
    def __init__(self, locks: Iterable[SwapLock]) -> None:
        self._guard = threading.Lock()
        self._held = set(locks)
        # Nested acquires per lock. One that outlives the hold still balances here, not on the real lock.
        self._nested: dict[SwapLock, int] = {}

    def covers(self, lock: SwapLock) -> bool:
        return lock in self._held

    def enter(self, lock: SwapLock) -> bool:
        with self._guard:
            if lock not in self._held:
                return False
            self._nested[lock] = self._nested.get(lock, 0) + 1
            return True

    def leave(self, lock: SwapLock) -> bool:
        with self._guard:
            if not self._nested.get(lock):
                return False
            self._nested[lock] -= 1
            return True

    def let_go(self, locks: Iterable[SwapLock]) -> None:
        """Gives these up early; work started under the hold takes them like anyone else from here on."""
        with self._guard:
            given = self._held.intersection(locks)
            self._held -= given
        for lock in given:
            lock._lock.release()


def covers(lock: SwapLock) -> bool:
    """This code runs inside a hold of ``lock``."""
    held = _current.get()
    return held is not None and held.covers(lock)


def active() -> bool:
    held = _current.get()
    return held is not None and bool(held._held)


@contextlib.asynccontextmanager
async def hold(locks: Iterable[SwapLock], cancel_event: threading.Event, wait_s: float):
    """Yields the :class:`Hold`, or None when a stop or ``wait_s`` came first. Takes every lock or none, so
    it never waits on one while keeping another from the request that has it."""
    locks = tuple(locks)
    end = time.monotonic() + wait_s
    while True:
        taken = []
        for lock in locks:
            if not lock._lock.acquire(blocking = False):
                break
            taken.append(lock)
        if len(taken) == len(locks):
            break
        for lock in taken:
            lock._lock.release()
        if cancel_event.is_set() or time.monotonic() >= end:
            yield None
            return
        await asyncio.sleep(_RETRY_S)
    held = Hold(locks)
    token = _current.set(held)
    try:
        yield held
    finally:
        _current.reset(token)
        held.let_go(locks)
