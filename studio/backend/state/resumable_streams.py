# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat replies outlive the connection in memory only; only Stop or logout end them."""

from __future__ import annotations

import asyncio
import re
import time
from contextvars import ContextVar
from typing import AsyncIterator, Optional

from starlette.responses import StreamingResponse

from loggers import get_logger

logger = get_logger(__name__)

RESUMABLE_STREAM_HEADER = "X-Unsloth-Resumable-Stream"
_KEEP_AFTER_DONE_S = 600.0
_MAX_LIVE = 64
_MAX_KEPT = 128
_MAX_BUFFER = 8 * 1024 * 1024
_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")
ENDED = object()


class _Stream:
    __slots__ = (
        "owner",
        "data",
        "base",
        "done",
        "changed",
        "task",
        "finished_at",
        "cancelled",
        "readers",
        "left_at",
    )

    def __init__(self, owner: tuple[str, str]) -> None:
        self.owner = owner
        self.data = bytearray()
        self.base = 0  # absolute offset of data[0]
        self.done = False
        self.changed = asyncio.Event()
        self.task: Optional[asyncio.Task] = None
        self.finished_at = 0.0
        self.cancelled = False
        self.readers = 0
        self.left_at = time.monotonic()

    @property
    def end(self) -> int:
        return self.base + len(self.data)

    def append(self, chunk: bytes) -> None:
        self.data += chunk
        if len(self.data) > _MAX_BUFFER:
            # Never into the newest chunk: one frame (an inline image) can outgrow the cap.
            drop = min(len(self.data) - _MAX_BUFFER // 2, len(self.data) - len(chunk))
            del self.data[:drop]
            self.base += drop
        self.wake()

    def wake(self) -> None:
        event, self.changed = self.changed, asyncio.Event()
        event.set()

    def finish(self) -> None:
        self.done = True
        self.finished_at = time.monotonic()
        self.wake()
        try:
            asyncio.get_running_loop().call_later(_KEEP_AFTER_DONE_S + 1, _sweep)
        except RuntimeError:
            pass


_STREAMS: dict[str, _Stream] = {}
_CURRENT: ContextVar[Optional[str]] = ContextVar("unsloth_resumable_stream", default = None)


def valid_id(stream_id: object) -> bool:
    return isinstance(stream_id, str) and _ID.fullmatch(stream_id) is not None


def _sweep() -> None:
    cutoff = time.monotonic() - _KEEP_AFTER_DONE_S
    finished = sorted((s.finished_at, i) for i, s in _STREAMS.items() if s.done)
    excess = len(_STREAMS) - _MAX_KEPT + 1
    for index, (finished_at, stream_id) in enumerate(finished):
        if finished_at < cutoff or index < excess:
            del _STREAMS[stream_id]


def reserve(stream_id: object, owner: tuple[str, str]) -> bool:
    """On False the caller keeps cancel-on-disconnect."""
    if not valid_id(stream_id):
        return False
    _sweep()
    if stream_id in _STREAMS or sum(not s.done for s in _STREAMS.values()) >= _MAX_LIVE:
        return False
    _STREAMS[stream_id] = _Stream(owner)
    _CURRENT.set(stream_id)
    return True


def unread_s() -> float:
    """How long nobody has read the reply that this context generates; 0 for any other reply."""
    stream = _STREAMS.get(_CURRENT.get() or "")
    if stream is None or stream.readers:
        return 0.0
    return time.monotonic() - stream.left_at


def release(stream_id: Optional[str]) -> None:
    stream = _STREAMS.get(stream_id) if stream_id is not None else None
    if stream is not None and stream.task is None:
        stream.finish()


async def _pump(stream: _Stream, body: AsyncIterator, cleanup, activity, claim) -> None:
    stopped = stream.cancelled
    failed = True
    try:
        if not stopped:
            async for chunk in body:
                stream.append(chunk if isinstance(chunk, (bytes, bytearray)) else chunk.encode())
                # Let woken readers copy it before the next chunk can trim it.
                await asyncio.sleep(0)
                if stream.cancelled:
                    stopped = True
                    break
        failed = stopped or stream.cancelled
    except Exception:
        logger.exception("Resumable chat stream failed")
    finally:
        # As a disconnect does on a normal stream, so its CancelledError handler runs.
        if stopped and stream.end and hasattr(body, "athrow"):
            try:
                await body.athrow(asyncio.CancelledError())
            except (asyncio.CancelledError, Exception):
                pass
        if hasattr(body, "aclose"):
            try:
                await body.aclose()
            except Exception:
                pass
        # Nothing yielded: the generator may never have entered its finally.
        if cleanup is not None and not stream.end:
            try:
                await cleanup()
            except Exception:
                pass
        if activity is not None:
            activity.finish()
        try:
            if claim:
                from core.inference.token_limit import refund_if_unused
                await refund_if_unused(claim, failed = failed)
        finally:
            stream.finish()


async def _follow(stream: _Stream, offset: int) -> AsyncIterator[bytes]:
    stream.readers += 1
    try:
        while offset >= stream.base:
            if offset < stream.end:
                chunk = bytes(stream.data[offset - stream.base :])
                offset += len(chunk)
                yield chunk
            elif stream.done:
                return
            else:
                await stream.changed.wait()
    finally:
        stream.readers -= 1
        stream.left_at = time.monotonic()


def wrap(
    stream_id: Optional[str],
    response,
    scope = None,
):
    if stream_id is None:
        return response
    if not isinstance(response, StreamingResponse):
        release(stream_id)
        return response
    from core.inference import llama_keepwarm
    from core.inference.api_monitor import override_claim

    stream = _STREAMS[stream_id]
    cleanup = getattr(response, "_unstarted_cleanup", None)
    response._unstarted_cleanup = None
    activity = None
    if not (isinstance(scope, dict) and scope.get(llama_keepwarm._UNTRACKED_SCOPE_KEY)):
        activity = llama_keepwarm.InferenceActivityReservation()
        activity.reserve()
        activity.start_admitted()
        llama_keepwarm.transfer_request_count(scope)
    claim = override_claim()
    if claim and claim.get("spent"):
        claim["detached"] = True
    else:
        claim = None
    stream.task = asyncio.create_task(
        _pump(stream, response.body_iterator, cleanup, activity, claim)
    )
    # Of its own class: the chat routes' responses notice a closed connection only at the next chunk.
    follower = StreamingResponse(
        _follow(stream, 0), status_code = response.status_code, background = response.background
    )
    follower.raw_headers = response.raw_headers
    return follower


def resume(stream_id: str, owner: tuple[str, str], offset: int):
    """Returns a follower from offset, ENDED if the stream was read to its end, or None if unknown or not kept."""
    _sweep()
    stream = _STREAMS.get(stream_id)
    if stream is None or stream.owner != owner or not stream.base <= offset <= stream.end:
        return None
    if stream.done and offset == stream.end:
        return ENDED
    return _follow(stream, offset)


def stopped(stream_id: str) -> bool:
    stream = _STREAMS.get(stream_id)
    return stream is not None and stream.cancelled


def cancel(stream_id: str, owner: tuple[str, str]) -> bool:
    stream = _STREAMS.get(stream_id)
    if stream is None or stream.owner != owner:
        return False
    stream.cancelled = True
    return True


def cancel_owner(owner: tuple[str, str]) -> int:
    live = [s for s in _STREAMS.values() if s.owner == owner and not s.done]
    for stream in live:
        stream.cancelled = True
    return len(live)
