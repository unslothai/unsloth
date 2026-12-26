# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio


async def wait_for_frame(
    event: asyncio.Event,
    task: asyncio.Task,
    *,
    timeout: float = 20.0,
    what: str = "the expected SSE frame",
) -> None:
    waiter = asyncio.ensure_future(event.wait())
    try:
        done, _ = await asyncio.wait(
            {waiter, task}, timeout = timeout, return_when = asyncio.FIRST_COMPLETED
        )
        # Check the task first, or a raise after set() is lost.
        if task in done:
            exc = task.exception()
            if exc is not None:
                when = "after" if event.is_set() else "before"
                raise AssertionError(f"the request failed {when} {what} was sent: {exc!r}") from exc
        if waiter in done:
            return
        if task in done:
            raise AssertionError(f"the request completed without sending {what}")
        raise AssertionError(
            f"timed out after {timeout}s waiting for {what}, and the request task is still "
            f"running: the path is parked rather than failing"
        )
    finally:
        waiter.cancel()
