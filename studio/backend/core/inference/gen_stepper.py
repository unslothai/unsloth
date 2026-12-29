# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextvars
import queue
import threading
import weakref
from collections.abc import AsyncGenerator

_IDLE_EXIT_S = 30.0


def _resolve(future: asyncio.Future, result, error) -> None:
    if future.cancelled():
        return
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)


def _waker(requests: queue.SimpleQueue):
    # SimpleQueue.put is reentrant, so this is safe from a weakref callback run by the GC.
    return lambda _ref: requests.put(None)


def _work(ref, requests: queue.SimpleQueue) -> None:
    # Holds the stepper only during a step, so a dropped stream's generator is finalized at once.
    while True:
        try:
            request = requests.get(timeout = _IDLE_EXIT_S)
        except queue.Empty:
            stepper = ref()
            if stepper is None:
                return
            with stepper._lock:
                if requests.empty():
                    stepper._running = False
                    return
            del stepper
            continue
        if request is None:
            return
        loop, future, context, default = request
        stepper = ref()
        if stepper is None:
            return
        try:
            result, error = context.run(next, stepper._gen, default), None
        except BaseException as exc:
            result, error = None, exc
        del stepper
        try:
            loop.call_soon_threadsafe(_resolve, future, result, error)
        except RuntimeError:
            pass
        del request, loop, future, context, default, result, error


class ThreadStepper:
    """A cancelled await abandons the step, which still finishes."""

    __slots__ = ("_gen", "_lock", "_requests", "_running", "__weakref__")

    def __init__(self, gen):
        self._gen = gen
        self._lock = threading.Lock()
        self._requests = queue.SimpleQueue()
        self._running = False

    async def next(self, default):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        request = (loop, future, contextvars.copy_context(), default)
        with self._lock:
            if not self._running:
                threading.Thread(
                    target = _work,
                    args = (weakref.ref(self, _waker(self._requests)), self._requests),
                    name = "studio-gen-step",
                    daemon = True,
                ).start()
                self._running = True
            self._requests.put(request)
        return await future


def stepper(gen):
    if not isinstance(gen, AsyncGenerator):
        return ThreadStepper(gen).next

    async def step(default):
        return await anext(gen, default)

    return step


async def close_generator(gen) -> None:
    if isinstance(gen, AsyncGenerator):
        await gen.aclose()
        return
    try:
        # Off the event loop so a disconnect can't stall it.
        await asyncio.to_thread(gen.close)
    except (RuntimeError, ValueError):
        pass
