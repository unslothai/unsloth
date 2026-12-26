# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import inspect
import queue
import threading
import time
from typing import Any, Callable, Generator, Sequence

from loggers import get_logger

# A credential split across two chunks would match the pattern in neither half.
_SECRET_PREFIXES = ("sk-unsloth-", "desktop-")
_SECRET_SCAN_TAIL = 128
_SECRET_TERMINATORS = frozenset(" \t\r\n\"'`,;)]}")


def _hold_back_partial_secret(text: str) -> int:
    tail_start = max(0, len(text) - _SECRET_SCAN_TAIL)
    tail = text[tail_start:]
    best = len(text)
    for prefix in _SECRET_PREFIXES:
        index = tail.rfind(prefix)
        while index != -1:
            absolute = tail_start + index
            rest = text[absolute + len(prefix) :]
            if not rest or not _SECRET_TERMINATORS.intersection(rest):
                best = min(best, absolute)
            index = tail.rfind(prefix, 0, index)
    for prefix in _SECRET_PREFIXES:
        for length in range(min(len(prefix) - 1, len(text)), 0, -1):
            if text.endswith(prefix[:length]):
                best = min(best, len(text) - length)
                break
    return best


logger = get_logger(__name__)


def accepts_kwarg(func: Callable[..., str], name: str) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def accepts_output_callback(func: Callable[..., str]) -> bool:
    return accepts_kwarg(func, "output_callback")


def search_images_kwargs(func: Callable[..., str], tool_name: str) -> dict[str, bool]:
    if tool_name != "web_search" or not accepts_kwarg(func, "search_images"):
        return {}
    from .search_images import search_images_enabled
    return {"search_images": True} if search_images_enabled() else {}


# Under common proxy idle caps (Cloudflare ~100 s, nginx 60 s).
TOOL_HEARTBEAT_INTERVAL_S = 10.0

# Delays the first approval keepalive so it cannot coalesce with the gated card.
TOOL_APPROVAL_FLUSH_DELAY_S = 0.05

_POLL_INTERVAL_S = 0.25

# A cancel-ignoring tool is left as a daemon rather than blocking teardown.
_WORKER_JOIN_TIMEOUT_S = 5.0

TOOL_OUTPUT_STREAM_MAX_CHARS = 400_000

_STREAM_CAPPED_NOTICE = "\n... (further live output not streamed)\n"


def _drain_queue(
    q: "queue.Queue",
    sentinel: object,
    max_chars: int | None,
    held: list | None = None,
) -> tuple[str, bool]:
    parts: list[str] = []
    total = 0
    dropping = False
    hit_sentinel = False
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            break
        if item is sentinel:
            hit_sentinel = True
            break
        if isinstance(item, dict):
            if held is not None:
                held.append(item)
            break
        if dropping:
            continue
        if max_chars is not None and total + len(item) > max_chars:
            parts.append(item[: max(0, max_chars - total) + 1])
            dropping = True
            continue
        parts.append(item)
        total += len(item)
    return "".join(parts), hit_sentinel


def stream_tool_execution(
    invoke: Callable[[Callable[[str], None]], str],
    *,
    tool_name: str,
    tool_call_id: str = "",
    cancel_event: Any = None,
    heartbeat_interval_s: float = TOOL_HEARTBEAT_INTERVAL_S,
    poll_interval_s: float = _POLL_INTERVAL_S,
    started_events: Sequence[dict] = (),
) -> Generator[dict, None, str]:
    output_queue: queue.Queue[Any] = queue.Queue()
    done_sentinel = object()
    outcome: dict[str, Any] = {}

    # Capped at the producer so a fast worker cannot queue unboundedly behind a slow client.
    accepted_output_chars = 0
    accepted_output_lock = threading.Lock()

    def _on_output(text: "str | dict") -> None:
        nonlocal accepted_output_chars
        if isinstance(text, dict):
            output_queue.put(dict(text))
            return
        if not text:
            return
        with accepted_output_lock:
            remaining = TOOL_OUTPUT_STREAM_MAX_CHARS + 1 - accepted_output_chars
            if remaining <= 0:
                return
            accepted = text[:remaining]
            accepted_output_chars += len(accepted)
        output_queue.put(accepted)

    def _run() -> None:
        try:
            outcome["result"] = invoke(_on_output)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller side
            outcome["error"] = exc
        finally:
            # Posted after the result or error is recorded.
            output_queue.put(done_sentinel)

    # The caller's context keeps a tool from resolving another account's roots.
    worker = threading.Thread(
        target = contextvars.copy_context().run,
        args = (_run,),
        daemon = True,
        name = f"tool-exec-{tool_name or 'unknown'}",
    )
    worker.start()

    # Paced by idle polls, not a clock: tests patch ``time.monotonic`` globally.
    idle_polls_per_heartbeat = max(1, int(round(heartbeat_interval_s / poll_interval_s)))
    idle_polls = 0
    streamed_chars = 0
    stream_capped = False
    finished = False

    held: list[dict] = []

    def _drain_pending(max_chars: int | None = None) -> str:
        nonlocal finished
        text, hit_sentinel = _drain_queue(output_queue, done_sentinel, max_chars, held)
        if hit_sentinel:
            finished = True
        return text

    def _drain_and_drop() -> None:
        nonlocal finished
        while True:
            try:
                item = output_queue.get_nowait()
            except queue.Empty:
                return
            if item is done_sentinel:
                finished = True
                return
            if isinstance(item, dict):
                held.append(item)

    carry = ""

    def _masked(text: str, *, final: bool) -> "tuple[str, str]":
        from core.inference.tool_loop_controller import redact_studio_credentials

        combined = carry + text
        if final:
            return redact_studio_credentials(combined), ""
        split = _hold_back_partial_secret(combined)
        return redact_studio_credentials(combined[:split]), combined[split:]

    abnormal_exit = False
    try:
        for event in started_events:
            yield event
        while not finished or held:
            try:
                item = held.pop(0) if held else output_queue.get(timeout = poll_interval_s)
            except queue.Empty:
                # A disconnect sets cancel_event; heartbeat now so the route tears down at once.
                if cancel_event is not None and cancel_event.is_set():
                    yield {"type": "heartbeat"}
                    continue
                idle_polls += 1
                if idle_polls >= idle_polls_per_heartbeat:
                    idle_polls = 0
                    yield {"type": "heartbeat"}
                continue

            if item is done_sentinel:
                break

            if isinstance(item, dict):
                idle_polls = 0
                yield {
                    **item,
                    "type": "tool_output",
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "text": "",
                }
                continue

            if stream_capped:
                _drain_and_drop()
                if finished:
                    continue
                time.sleep(poll_interval_s)
                idle_polls += 1
                if idle_polls >= idle_polls_per_heartbeat:
                    idle_polls = 0
                    yield {"type": "heartbeat"}
                continue

            budget = TOOL_OUTPUT_STREAM_MAX_CHARS - streamed_chars
            chunk = item + _drain_pending(max_chars = budget - len(item))
            idle_polls = 0
            if streamed_chars + len(chunk) > TOOL_OUTPUT_STREAM_MAX_CHARS:
                chunk = chunk[: max(0, TOOL_OUTPUT_STREAM_MAX_CHARS - streamed_chars)]
                chunk += _STREAM_CAPPED_NOTICE
                stream_capped = True
            streamed_chars += len(chunk)
            if chunk:
                # The capped chunk is the last one sent, so flush the carry with it.
                emit, carry = _masked(chunk, final = stream_capped)
                if emit:
                    yield {
                        "type": "tool_output",
                        "tool_name": tool_name,
                        "tool_call_id": tool_call_id,
                        "text": emit,
                    }
        if carry:
            emit, carry = _masked("", final = True)
            if emit:
                yield {
                    "type": "tool_output",
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "text": emit,
                }
    except BaseException:
        # Abnormal exit only: cancel_event is shared across the turn's tool calls.
        abnormal_exit = True
        if cancel_event is not None:
            try:
                cancel_event.set()
            except Exception:
                pass
        raise
    finally:
        # Abnormal exit: zero-timeout join so teardown never blocks the event loop.
        worker.join(timeout = 0 if abnormal_exit else _WORKER_JOIN_TIMEOUT_S)

    error = outcome.get("error")
    if error is not None:
        raise error
    return outcome.get("result")
