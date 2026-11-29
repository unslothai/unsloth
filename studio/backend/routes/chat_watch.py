# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Push chat revision changes over one authenticated stream, so other devices need not poll."""

from __future__ import annotations

import asyncio
import json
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


def _encode_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii = False, separators = (",", ":"))


async def chat_watch_frames(
    thread_ids: list[str],
    after: int,
    *,
    read_revisions: Callable[[list[str]], tuple[int, dict[str, int]]] = get_chat_history_revisions,
    poll_ms: int = 750,
    keepalive_ms: int = 15_000,
) -> AsyncIterator[str]:
    """A frame per revision change; the cursor and snapshots live per call, never module-wide."""
    last_revision = after
    last_threads: dict[str, int] | None = None
    last_sent = time.monotonic()
    poll_s = max(poll_ms, 1) / 1000.0
    keepalive_s = max(keepalive_ms, 1) / 1000.0
    first_read = True
    while True:
        # Blocking SQLite read, so it must not run on the event loop.
        revision, threads = await asyncio.to_thread(read_revisions, thread_ids)
        # A cursor from a reset or reinstalled database sits ahead of this one; snapshot once
        # rather than waiting for the counter to catch up.
        baseline = first_read and revision < after
        changed = revision != last_revision or (
            last_threads is not None and threads != last_threads
        )
        if baseline or changed:
            last_revision = revision
            last_threads = threads
            last_sent = time.monotonic()
            frame = _encode_json({"revision": revision, "threads": threads})
            yield f"data: {frame}\n\n"
        elif time.monotonic() - last_sent >= keepalive_s:
            last_sent = time.monotonic()
            yield _KEEPALIVE_FRAME
        first_read = False
        await asyncio.sleep(poll_s)


# POST only: a Quick Tunnel buffers a GET stream until it closes and delivers no first byte.
@router.post("/watch")
async def chat_watch(
    thread_id: list[str] = Query(default_factory = list, alias = "threadId"),
    after: int = Query(0, ge = 0),
    keepalive_ms: int = Query(15_000, ge = 1),
    current_subject: str = Depends(get_current_subject),
):
    """Stream revision changes after `after`, so a second device syncs in about a second."""
    if len(thread_id) > _REVISION_THREADS_MAX:
        raise HTTPException(
            status_code = 400,
            detail = f"At most {_REVISION_THREADS_MAX} thread ids per request",
        )
    read_revisions = get_chat_history_revisions
    if policy.installation_has_managed_accounts():
        # The read runs in a worker thread; pin the request's account for its database.
        read_revisions = partial(run_as, current_account(), get_chat_history_revisions)
    return StreamingResponse(
        chat_watch_frames(
            thread_id,
            after,
            read_revisions = read_revisions,
            keepalive_ms = keepalive_ms,
        ),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
