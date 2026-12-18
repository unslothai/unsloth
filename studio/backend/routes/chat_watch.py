# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Push chat revision changes over one authenticated stream, so other devices need not poll."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from auth import policy
from auth.authentication import get_current_subject
from routes.chat_history import _REVISION_THREADS_MAX
from storage.studio_db import get_chat_history_revisions
from utils.account_context import current_account, run_as

router = APIRouter()

_KEEPALIVE_FRAME = ": keep-alive\n\n"
_DEFAULT_KEEPALIVE_MS = 15_000
# A browser opens at most a couple of watches (open chat plus sidebar); 16 leaves room for
# several paired devices while bounding the per-process poll load, and every slot frees on
# disconnect.
_MAX_WATCH_STREAMS = 16
_watch_stream_slots = threading.BoundedSemaphore(_MAX_WATCH_STREAMS)


def get_keepalive_ms() -> int:
    """The server's keepalive interval; a dependency, so it is not part of the request surface."""
    return _DEFAULT_KEEPALIVE_MS


def _validated_keepalive_ms(value: int) -> int:
    if value < 1:
        raise HTTPException(status_code = 422, detail = "keepalive_ms must be at least 1")
    return value


def _encode_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii = False, separators = (",", ":"))


async def chat_watch_frames(
    thread_ids: list[str],
    after: int,
    *,
    read_revisions: Callable[[list[str]], tuple[int, dict[str, int]]] = get_chat_history_revisions,
    poll_ms: int = 750,
    keepalive_ms: int = _DEFAULT_KEEPALIVE_MS,
) -> AsyncIterator[str]:
    """A frame per revision change; the cursor and snapshots live per call, never module-wide."""
    last_revision = after
    last_sent = time.monotonic()
    poll_s = max(poll_ms, 1) / 1000.0
    keepalive_s = max(keepalive_ms, 1) / 1000.0
    while True:
        # Blocking SQLite read, so it must not run on the event loop.
        revision, threads = await asyncio.to_thread(read_revisions, thread_ids)
        # A cursor from a reset or reinstalled database sits ahead of this one; the
        # inequality emits that snapshot instead of waiting for the counter to catch up.
        if revision != last_revision:
            last_revision = revision
            last_sent = time.monotonic()
            frame = _encode_json({"revision": revision, "threads": threads})
            yield f"data: {frame}\n\n"
        elif time.monotonic() - last_sent >= keepalive_s:
            last_sent = time.monotonic()
            yield _KEEPALIVE_FRAME
        await asyncio.sleep(poll_s)


class _WatchStreamingResponse(StreamingResponse):
    """Holds a watch slot until the response finishes, even when the body never starts."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            _watch_stream_slots.release()


# POST only: a Quick Tunnel buffers a GET stream until it closes and delivers no first byte.
@router.post("/watch")
async def chat_watch(
    thread_id: list[str] = Query(default_factory = list, alias = "threadId"),
    after: int = Query(0, ge = 0),
    keepalive_ms: int = Depends(get_keepalive_ms),
    current_subject: str = Depends(get_current_subject),
):
    """Stream revision changes after `after`, so a second device syncs in about a second."""
    if len(thread_id) > _REVISION_THREADS_MAX:
        raise HTTPException(
            status_code = 400,
            detail = f"At most {_REVISION_THREADS_MAX} thread ids per request",
        )
    keepalive_ms = _validated_keepalive_ms(keepalive_ms)
    if not _watch_stream_slots.acquire(blocking = False):
        raise HTTPException(
            status_code = 429,
            detail = f"At most {_MAX_WATCH_STREAMS} concurrent watch streams per server",
        )
    try:
        read_revisions = get_chat_history_revisions
        if policy.installation_has_managed_accounts():
            # The read runs in a worker thread; pin the request's account for its database.
            read_revisions = partial(run_as, current_account(), get_chat_history_revisions)
        return _WatchStreamingResponse(
            chat_watch_frames(
                thread_id,
                after,
                read_revisions = read_revisions,
                keepalive_ms = keepalive_ms,
            ),
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except BaseException:
        _watch_stream_slots.release()
        raise
