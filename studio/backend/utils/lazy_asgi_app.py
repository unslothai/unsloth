# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Builds a mounted ASGI app on first request; its lifespan enters and exits in one host task, as anyio needs."""

from __future__ import annotations

import logging
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator, Callable, Optional

import anyio
import anyio.to_thread

from utils.code_integrity import refused_library_message

logger = logging.getLogger(__name__)


def _refused(error: Exception) -> Optional[str]:
    return refused_library_message(error, "Using Unsloth from other apps (MCP)")


def combine_lifespans(*lifespans: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Enters lifespans in order, exits in reverse; later yielded dict keys win."""

    @asynccontextmanager
    async def combined(app: Any) -> AsyncIterator[dict]:
        merged: dict = {}
        async with AsyncExitStack() as stack:
            for lifespan in lifespans:
                result = await stack.enter_async_context(lifespan(app))
                if result is not None:
                    merged.update(result)
            yield merged

    return combined


class _Cycle:
    def __init__(self) -> None:
        self.wanted = anyio.Event()
        self.ready = anyio.Event()
        self.stopping = anyio.Event()
        self.app: Any = None
        self.error: Optional[BaseException] = None


class LazyLifespanApp:
    def __init__(
        self,
        build: Callable[[], Any],
        *,
        wanted_at_startup: Callable[[], bool] = lambda: False,
    ) -> None:
        self._build = build
        self._wanted_at_startup = wanted_at_startup
        self._built: Any = None
        self._build_lock = threading.Lock()
        self._cycle: Optional[_Cycle] = None

    @property
    def built(self) -> bool:
        return self._built is not None

    def build(self) -> Any:
        built = self._built
        if built is not None:
            return built
        with self._build_lock:
            if self._built is None:
                self._built = self._build()
            return self._built

    def _startup_wants(self) -> bool:
        try:
            return bool(self._wanted_at_startup())
        except Exception:
            return False

    async def _host(self, cycle: _Cycle) -> None:
        while await self._host_once(cycle):
            pass

    async def _host_once(self, cycle: _Cycle) -> bool:
        """True after a library that Windows blocked: it can accept the file later, so the next request tries again."""
        await cycle.wanted.wait()
        if cycle.stopping.is_set():
            cycle.error = RuntimeError("The parent app is shutting down")
            cycle.ready.set()
            return False
        entered = False
        try:
            app = self._built
            if app is None:
                app = await anyio.to_thread.run_sync(self.build)
            async with app.router.lifespan_context(app):
                entered = True
                cycle.app = app
                cycle.error = None
                cycle.ready.set()
                await cycle.stopping.wait()
        except Exception as exc:
            # Shutdown failures must propagate, as with an eager lifespan.
            if entered:
                raise
            cycle.error = exc
            ready = cycle.ready
            again = _refused(exc) is not None
            if again:
                cycle.wanted, cycle.ready = anyio.Event(), anyio.Event()
            ready.set()
            return again and not cycle.stopping.is_set()
        return False

    async def _ready(self, cycle: _Cycle) -> Any:
        cycle.wanted.set()
        await cycle.ready.wait()
        if cycle.error is not None:
            raise RuntimeError("The mounted app failed to start") from cycle.error
        return cycle.app

    @asynccontextmanager
    async def lifespan(self, app: Any) -> AsyncIterator[None]:
        cycle = _Cycle()
        # If already built or wanted at startup, build and start now, so startup still fails if it cannot.
        start_now = self._built is not None or await anyio.to_thread.run_sync(self._startup_wants)
        if start_now and self._built is None:
            try:
                await anyio.to_thread.run_sync(self.build)
            except Exception as exc:
                # Windows blocks a library of this app only: Studio starts, and each request tries again.
                if (refused := _refused(exc)) is None:
                    raise
                logger.warning(refused)
                start_now = False
        async with anyio.create_task_group() as tg:
            tg.start_soon(self._host, cycle)
            self._cycle = cycle
            try:
                if start_now:
                    await self._ready(cycle)
                yield
            finally:
                if self._cycle is cycle:
                    self._cycle = None
                cycle.stopping.set()
                cycle.wanted.set()

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        cycle = self._cycle
        if scope["type"] == "lifespan" or cycle is None or cycle.stopping.is_set():
            # No parent lifespan: the request passes on unstarted, as an eager build would.
            app = self._built
            if app is None:
                app = await anyio.to_thread.run_sync(self.build)
        else:
            try:
                app = await self._ready(cycle)
            except RuntimeError as exc:
                if scope["type"] != "http" or (refused := _refused(exc)) is None:
                    raise
                from starlette.responses import JSONResponse
                app = JSONResponse({"detail": refused}, status_code = 503)
        await app(scope, receive, send)
