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
# Generating at once; finished replies are kept up to _MAX_KEPT, oldest evicted first.
_MAX_LIVE = 64
_MAX_KEPT = 256
# Replay memory: a stream keeps at most its last _MAX_BUFFER bytes (a reader further behind gets a
# 404 and the turn reads as interrupted), and finished replies together at most _MAX_KEPT_BYTES.
_MAX_BUFFER = 8 * 1024 * 1024
_MAX_KEPT_BYTES = 128 * 1024 * 1024
# Stop ends a generation through its own cancel path; only one still running after this is cancelled
# outright, which can cut its teardown short.
_STOP_GRACE_S = 10.0
_EVICTED_FRAME = (
    b'\n\ndata: {"error": {"message": "This reply got too far ahead of the connection to resume. '
    b'Please retry."}}\n\n'
)
_FAILED_FRAME = b'\n\ndata: {"error": {"message": "Generation failed. Please retry."}}\n\n'
_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")
# A reply read to its end, which the route tells apart from one it no longer has (expired, evicted).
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
        "started",
        "closing",
    )

    def __init__(self, owner: tuple[str, str]) -> None:
        self.owner = owner
        self.data = bytearray()
        # Absolute offset of data[0]; offsets readers send are absolute.
        self.base = 0
        self.done = False
        self.changed = asyncio.Event()
        self.task: Optional[asyncio.Task] = None
        self.finished_at = 0.0
        self.cancelled = False
        self.started = False
        self.closing = False

    @property
    def end(self) -> int:
        return self.base + len(self.data)

    def append(self, chunk: bytes) -> None:
        self.data += chunk
        if len(self.data) > _MAX_BUFFER:
            # Never into the newest chunk: one frame can outgrow the cap (an inline image), and a
            # caught-up reader has not read it yet.
            drop = min(len(self.data) - _MAX_BUFFER // 2, len(self.data) - len(chunk))
            if drop > 0:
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
        # Enforce the kept-bytes budget now, not on the next request.
        _sweep()
        # An idle server gets no next reservation to sweep, so expire this one on a timer.
        try:
            asyncio.get_running_loop().call_later(_KEEP_AFTER_DONE_S + 1, _sweep)
        except RuntimeError:
            pass

    def cancel(self) -> None:
        if self.cancelled:
            return
        # Seen by the generation's disconnect watchers and, at its next yield, by the producer.
        self.cancelled = True
        try:
            asyncio.get_running_loop().call_later(_STOP_GRACE_S, self._force_stop)
        except RuntimeError:
            pass

    def _force_stop(self) -> None:
        # Before its first step a cancelled task never runs its finally; the flag stops it instead.
        if self.task is not None and self.started and not self.closing:
            self.task.cancel()


_STREAMS: dict[str, _Stream] = {}
# Stops for ids not reserved yet (the POST still queued): that POST then keeps cancel-on-disconnect.
_STOPPED_EARLY: dict[str, tuple[tuple[str, str], float]] = {}


def valid_id(stream_id: object) -> bool:
    return isinstance(stream_id, str) and _ID.fullmatch(stream_id) is not None


def _sweep() -> None:
    cutoff = time.monotonic() - _KEEP_AFTER_DONE_S
    for stream_id, (_, stopped_at) in list(_STOPPED_EARLY.items()):
        if stopped_at < cutoff:
            del _STOPPED_EARLY[stream_id]
    finished = sorted(
        (stream.finished_at, stream_id) for stream_id, stream in _STREAMS.items() if stream.done
    )
    excess = len(_STREAMS) - _MAX_KEPT + 1
    kept_bytes = sum(len(_STREAMS[stream_id].data) for _, stream_id in finished)
    for index, (finished_at, stream_id) in enumerate(finished):
        if finished_at < cutoff or index < excess or kept_bytes > _MAX_KEPT_BYTES:
            kept_bytes -= len(_STREAMS[stream_id].data)
            del _STREAMS[stream_id]


def reserve(stream_id: object, owner: tuple[str, str]) -> bool:
    """False for a malformed or taken id or a full table: the caller keeps cancel-on-disconnect."""
    if not valid_id(stream_id):
        return False
    _sweep()
    if stream_id in _STREAMS or stream_id in _STOPPED_EARLY:
        return False
    if sum(not s.done for s in _STREAMS.values()) >= _MAX_LIVE:
        return False
    _STREAMS[stream_id] = _Stream(owner)
    return True


def release(stream_id: Optional[str]) -> None:
    """End a reservation whose request never produced a stream; a waiting reattach sees it end."""
    stream = _STREAMS.get(stream_id) if stream_id is not None else None
    if stream is not None and stream.task is None:
        stream.finish()


async def _pump(
    stream: _Stream,
    body: AsyncIterator,
    cleanup,
    activity,
    scope,
    admitted = False,
) -> None:
    stream.started = True
    completed = False
    interrupted = False
    if activity is not None:
        from core.inference import llama_keepwarm

        # Code in the generation asks whether its chat is counted (tool calls discount exactly it),
        # and flags a failed reply on the request scope the middleware decides its slot claim on.
        if not (isinstance(scope, dict) and scope.get(llama_keepwarm._TRACKED_SCOPE_KEY)):
            scope = {llama_keepwarm._TRACKED_SCOPE_KEY: True}
        llama_keepwarm.set_current_response_scope(scope)
    try:
        # A Stop or logout before the producer started: the finally still releases everything.
        if stream.cancelled:
            return
        async for chunk in body:
            stream.append(chunk if isinstance(chunk, (bytes, bytearray)) else chunk.encode("utf-8"))
            # Let woken readers copy it before a next chunk can trim it from the buffer.
            await asyncio.sleep(0)
            if stream.cancelled:
                interrupted = True
                break
        completed = not stream.cancelled
    except asyncio.CancelledError:
        interrupted = True
        raise
    except Exception:
        logger.exception("Resumable chat stream failed")
        # Not a clean end: after a tool round's finish_reason that would read as a finished reply.
        stream.append(_FAILED_FRAME)
    finally:
        stream.closing = True
        # A Stop is delivered at the generator's yield as the cancellation a dropped connection is
        # there: its CancelledError handler (e.g. finishing the API monitor row) never sees aclose().
        athrow = getattr(body, "athrow", None)
        if interrupted and athrow is not None:
            try:
                await athrow(asyncio.CancelledError())
            except (asyncio.CancelledError, Exception):
                pass
        # Closing the generator runs its cleanup, which is what stops the generation.
        aclose = getattr(body, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
        # Nothing yielded: the generator may never have entered its finally. A Stop can also land
        # mid-finally (after a cancel_id stop) and cut it short. The cleanup is idempotent.
        if cleanup is not None and (not stream.end or interrupted):
            try:
                await cleanup()
            except Exception:
                pass
        if activity is not None:
            # A reply finished through /resume never reaches the middleware's claim on its POST, so
            # the producer adopts the model as that would; before the count drops, as there.
            if completed and not scope.get(llama_keepwarm._RESPONSE_FAILED_SCOPE_KEY):
                llama_keepwarm._claim_non_preview_slot()
            elif not completed:
                # Stopped or crashed: the POST still attached then sees a clean end, which must not claim.
                llama_keepwarm.mark_response_failed(scope)
            # Released only after the claim, as the middleware does, or a preview could swap it out.
            if admitted:
                llama_keepwarm._note_admitted_end()
            activity.finish()
        stream.finish()


def _drain(task: asyncio.Task) -> None:
    """Consume a finished producer's outcome: a kept cancelled task otherwise holds the traceback,
    and with it the request and media the generator had in scope, for as long as the reply is kept."""
    try:
        task.result()
    except (asyncio.CancelledError, Exception):
        pass


async def _follow(stream: _Stream, offset: int) -> AsyncIterator[bytes]:
    while True:
        # Fell behind what is kept: say so, as a clean end after a tool round's finish_reason would
        # read as a finished reply. The leading blank line ends any partial frame first.
        if offset < stream.base:
            yield _EVICTED_FRAME
            return
        if offset < stream.end:
            chunk = bytes(stream.data[offset - stream.base :])
            offset += len(chunk)
            yield chunk
            continue
        if stream.done:
            return
        await stream.changed.wait()


def wrap(
    stream_id: Optional[str],
    response,
    scope = None,
):
    """Drive a reserved stream's body independently of its connection; anything else passes through."""
    if stream_id is None:
        return response
    if not isinstance(response, StreamingResponse):
        release(stream_id)
        return response
    from core.inference import llama_keepwarm

    stream = _STREAMS[stream_id]
    # The producer owns these now: a follower failing before its first byte must not tear them down.
    cleanup = getattr(response, "_unstarted_cleanup", None)
    response._unstarted_cleanup = None
    # Idle unload and swap guards count requests, and the producer outlives this one: it takes the
    # request's count over, so the generation is counted once. A remote-provider request opted out
    # of local tracking, so its producer stays out too.
    activity = None
    admitted = False
    if not (isinstance(scope, dict) and scope.get(llama_keepwarm._UNTRACKED_SCOPE_KEY)):
        activity = llama_keepwarm.InferenceActivityReservation()
        activity.reserve()
        activity.start_admitted()
        llama_keepwarm.transfer_request_count(scope)
        # The preview busy guard counts admitted turns: a dropped POST must not end this one's.
        admitted = llama_keepwarm.take_admitted_inference(scope)
    stream.task = asyncio.create_task(
        _pump(stream, response.body_iterator, cleanup, activity, scope, admitted)
    )
    stream.task.add_done_callback(_drain)
    response.body_iterator = _follow(stream, 0)
    return response


def resume(stream_id: str, owner: tuple[str, str], offset: int):
    """Also follows a reservation not yet producing, for a tab that lost the first response."""
    _sweep()
    stream = _STREAMS.get(stream_id)
    if stream is None or stream.owner != owner or offset > stream.end:
        return None
    if stream.done and offset == stream.end:
        return ENDED
    return _follow(stream, offset)


def stopped(stream_id: str) -> bool:
    stream = _STREAMS.get(stream_id)
    return stream is not None and stream.cancelled


def cancel(stream_id: str, owner: tuple[str, str]) -> bool:
    """Explicit Stop: with logout, the only way to end a reply its tab dropped."""
    stream = _STREAMS.get(stream_id)
    if stream is None:
        if valid_id(stream_id) and len(_STOPPED_EARLY) < _MAX_KEPT:
            _STOPPED_EARLY[stream_id] = (owner, time.monotonic())
        return False
    if stream.owner != owner:
        return False
    stream.cancel()
    return True


def cancel_owner(owner: tuple[str, str]) -> int:
    """Logout: stop every reply this account and user still has generating."""
    cancelled = 0
    for stream in list(_STREAMS.values()):
        if stream.owner == owner and not stream.done:
            stream.cancel()
            cancelled += 1
    return cancelled
