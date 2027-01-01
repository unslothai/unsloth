# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Refuse a picture or a clip whose folder is away before the model runs, not when it is saved."""

import asyncio
import contextvars
import threading
import time
from concurrent.futures import Future
from typing import Literal

from fastapi import HTTPException

from loggers import get_logger
from utils.paths import relocations

logger = get_logger(__name__)

# A drive that wakes up or a busy network share answers late. That is not "away", and the next pictures do not wait again.
_WAIT_SECONDS = 1.0
_TRUST_SECONDS = 60.0
_late: dict[str, tuple[float, Future]] = {}


def _ask(key: str) -> Future:
    answer: Future = Future()

    def run() -> None:
        try:
            answer.set_result(relocations.is_available(key))
        except Exception as exc:  # noqa: BLE001 -- saving reports it
            logger.warning("gallery_write.check_failed: %s", exc)
            answer.set_result(True)

    # Not the shared executor: a share that hangs would keep one of its threads.
    threading.Thread(target = contextvars.copy_context().run, args = (run,), daemon = True).start()
    return answer


async def _available(key: str) -> bool:
    asked, answer = _late.get(key, (0.0, None))
    if answer is not None:
        if not answer.done() or time.monotonic() - asked < _TRUST_SECONDS:
            return True
        del _late[key]
    answer = _ask(key)
    await asyncio.wait({asyncio.wrap_future(answer)}, timeout = _WAIT_SECONDS)
    if answer.done():
        return answer.result()
    _late[key] = (time.monotonic(), answer)
    return True


async def require_gallery_available(key: Literal["images", "videos"]) -> None:
    """Called when the work starts, so also when a queued order gets its turn. Saving checks again."""
    if not await _available(key):
        # No path: another account or an API client may read this.
        raise HTTPException(status_code = 409, detail = relocations.away_message(key))
