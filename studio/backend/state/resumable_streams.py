# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio UI chat streams that outlive their connection: the reply keeps generating into memory
and the tab reattaches by byte offset. Nothing is persisted, so browser-held keys and media stay
off disk; only an explicit Stop or logout ends the generation."""

from __future__ import annotations

import asyncio
import re
import time
from typing import AsyncIterator, Optional

from starlette.responses import StreamingResponse

from loggers import get_logger

logger = get_logger(__name__)

RESUMABLE_STREAM_HEADER = "X-Unsloth-Resumable-Stream"
# Long enough for a phone to come back from the background, short enough to free the reply.
_KEEP_AFTER_DONE_S = 600.0
_MAX_STREAMS = 64
_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")


class _Stream:
    __slots__ = ("owner", "data", "done", "changed", "task", "finished_at")

    def __init__(self, owner: tuple[str, str]) -> None:
        self.owner = owner
        self.data = bytearray()
        self.done = False
        self.changed = asyncio.Event()
        self.task: Optional[asyncio.Task] = None
        self.finished_at = 0.0

    def wake(self) -> None:
        event, self.changed = self.changed, asyncio.Event()
        event.set()


_STREAMS: dict[str, _Stream] = {}


def valid_id(stream_id: object) -> bool:
    return isinstance(stream_id, str) and _ID.fullmatch(stream_id) is not None


def _sweep() -> None:
    cutoff = time.monotonic() - _KEEP_AFTER_DONE_S
    for stream_id, stream in list(_STREAMS.items()):
        if stream.done and stream.finished_at < cutoff:
            del _STREAMS[stream_id]


def reserve(stream_id: object, owner: tuple[str, str]) -> bool:
    """False for a malformed or taken id or a full table: the caller keeps cancel-on-disconnect."""
    if not valid_id(stream_id):
        return False
    _sweep()
    if stream_id in _STREAMS or len(_STREAMS) >= _MAX_STREAMS:
        return False
    _STREAMS[stream_id] = _Stream(owner)
    return True


def release(stream_id: Optional[str]) -> None:
    """Drop a reservation whose request never produced a stream."""
    stream = _STREAMS.get(stream_id) if stream_id is not None else None
    if stream is not None and stream.task is None:
        del _STREAMS[stream_id]


async def _pump(stream: _Stream, body: AsyncIterator) -> None:
    try:
        async for chunk in body:
            stream.data += chunk if isinstance(chunk, (bytes, bytearray)) else chunk.encode("utf-8")
            stream.wake()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Resumable chat stream failed")
    finally:
        # Closing the generator runs its cleanup, which is what stops the generation.
        aclose = getattr(body, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
        stream.done = True
        stream.finished_at = time.monotonic()
        stream.wake()


async def _follow(stream: _Stream, offset: int) -> AsyncIterator[bytes]:
    while True:
        if offset < len(stream.data):
            chunk = bytes(stream.data[offset:])
            offset += len(chunk)
            yield chunk
            continue
        if stream.done:
            return
        await stream.changed.wait()


def wrap(stream_id: Optional[str], response):
    """Drive a reserved stream's body independently of its connection; anything else passes through."""
    if stream_id is None:
        return response
    if not isinstance(response, StreamingResponse):
        release(stream_id)
        return response
    stream = _STREAMS[stream_id]
    stream.task = asyncio.create_task(_pump(stream, response.body_iterator))
    response.body_iterator = _follow(stream, 0)
    return response


def resume(stream_id: str, owner: tuple[str, str], offset: int) -> Optional[AsyncIterator[bytes]]:
    stream = _STREAMS.get(stream_id)
    if stream is None or stream.owner != owner or stream.task is None or offset > len(stream.data):
        return None
    return _follow(stream, offset)


def cancel_owner(owner: tuple[str, str]) -> int:
    """Logout: stop every reply this account and user still has generating."""
    cancelled = 0
    for stream in list(_STREAMS.values()):
        if stream.owner == owner and stream.task is not None and not stream.done:
            stream.task.cancel()
            cancelled += 1
    return cancelled
