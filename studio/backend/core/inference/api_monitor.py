# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Callable, Optional

from utils.account_context import current_account, current_account_id
from storage.api_usage_db import (
    MAX_ENDPOINT_CHARS,
    APP,
    MAX_STATUS_CHARS,
    NO_API_KEY,
    ApiUsageReceipt,
    canonical_api_model,
    canonical_api_subject,
)


logger = logging.getLogger(__name__)
TerminalCallback = Callable[[ApiUsageReceipt], None]


_ENERGY_TTL = 60
_ENERGY_CAPACITY = 1024
_HOST_ENERGY_CAPACITY = 4096
# An empty account ID is forbidden by bind_account. Only the internal host
# meter can select this key, never a subject supplied by a monitor route.
_HOST_ENERGY = ("", "")


def _energy_key(subject: Optional[str]) -> Optional[tuple[str, str]]:
    if not subject:
        return None
    account = current_account()
    # A renamed account keeps its completion stream. Legacy callers may
    # report several independent subjects under the same owner context.
    return (account.account_id, "" if subject == account.username else subject)


@dataclass
class _EnergyBuffer:
    """Short-lived per-account completion history, independent of the UI list."""

    expires: float
    rows: deque[Optional[dict[str, Any]]]
    epoch: str = field(default_factory = lambda: uuid.uuid4().hex)
    sequence: int = 0
    edits: int = 0

    def redact(self, entry_id: Optional[str] = None) -> None:
        # A hole keeps every other sequence number intact. Clear discards
        # the prefix but keeps the subscription alive for new completions.
        self.edits += 1
        if entry_id is None:
            self.rows.clear()
        else:
            for index, row in enumerate(reversed(self.rows), start = 1):
                if row is not None and row["id"] == entry_id:
                    self.rows[-index] = None
                    break

    def read(self, after: str, *, notify_edits: bool) -> tuple[list[dict[str, Any]], bool]:
        epoch, _, value = after.partition(".")
        value, suffix, revision = value.partition(".")
        if suffix and not (
            revision.isascii()
            and revision.isdigit()
            and len(revision) <= 20
            and int(revision) <= self.edits
        ):
            return [], True
        seq = int(value) if value.isascii() and value.isdigit() and len(value) <= 20 else -1
        if epoch != self.epoch or not 0 <= seq <= self.sequence:
            return [], True
        count = self.sequence - seq
        # The public monitor also signals a change to previously read history.
        # For pricing, only gaps in the unread range invalidate the estimate.
        partial = notify_edits and (revision or "0") != str(self.edits)
        if not count:
            return [], partial
        rows = [row for row in islice(reversed(self.rows), count) if row is not None]
        rows.reverse()
        return rows, partial or len(rows) < count


def _energy_row(entry: ApiMonitorEntry, *, host: bool) -> dict[str, Any]:
    row = {
        "id": entry.id,
        "started_at": entry.started_at,
        "finished_at": entry.finished_at,
        "status": entry.status,
        "completion_tokens": entry.completion_tokens,
    }
    if not entry.generates_text:
        # Media and embeddings consume host time but produce no text tokens.
        row["generates_text"] = False
        row["completion_tokens"] = 0
    elif entry.many_outputs:
        # llama-server reports usage per choice. Only the last one is known.
        row["partial_tokens"] = True
    elif (
        entry.finished_at is not None
        and entry.completion_tokens is None
        and not entry.terminal_only
        and entry.predicted_n is not None
    ):
        # A cancelled stream can end before usage arrives. Preserve the last
        # measured lower bound without billing it. Chunks are not tokens.
        row["completion_tokens"] = entry.predicted_n
        row["partial_tokens"] = True
    if host:
        row["account_id"] = entry.account_id
    elif not entry.authenticated_usage:
        row["unattributed"] = True
    # Both active time and generation price use the process-local clock.
    row["started_monotonic"] = entry.started_monotonic
    row["finished_monotonic"] = entry.finished_monotonic
    return row


_MAX_ENTRIES = 50
_ACTIVITY_SECONDS = 7200
_ACTIVITY_LIMIT = 16384
_MAX_PROMPT_BYTES = 64 * 1024 * 1024
_MAX_REPLY_CHARS = 12000
_PREVIEW_CHARS = 360
_MAX_STREAM_TOOL_CALLS = 64
_MAX_STREAM_TOOL_FIELD_CHARS = 501
_MAX_DECODE_MS = 24 * 60 * 60 * 1000
_LIVE_RATE_MIN_MS = 250.0
# Far above any real context window; larger means a broken upstream payload.
_MAX_TOKEN_COUNT = 1 << 40

_DISABLE_ENV = "UNSLOTH_STUDIO_DISABLE_API_MONITOR"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _api_monitor_disabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in _TRUE_VALUES


def _token_count_or_none(value: Any) -> Optional[int]:
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # snapshot() divides by these; an unbounded int makes that division raise.
    if count < 0 or count > _MAX_TOKEN_COUNT:
        return None
    return count


def _finite_float_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _advance_updated_at(entry: "ApiMonitorEntry", now: Optional[float] = None) -> None:
    """Strictly advances even on a coarse or regressing wall clock."""
    observed = time.time() if now is None else now
    entry.updated_at = max(observed, math.nextafter(entry.updated_at, math.inf))


def _trim(text: Optional[str], limit: int) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    # Guard against limit < 3 (slice would underflow).
    if limit <= 3:
        return "..."[:limit]
    return text[: limit - 3] + "..."


@dataclass
class _OpenAIStreamToolCall:
    choice_index: int
    tool_index: int
    call_id: Optional[str] = None
    name: str = ""
    arguments: str = ""


def _stream_tool_fragment(fragment: Any, *, serialize_json: bool = False) -> Optional[str]:
    if fragment is None:
        return None
    if isinstance(fragment, str):
        return fragment
    return json.dumps(fragment, default = str) if serialize_json else str(fragment)


def _append_stream_tool_field(
    current: str,
    fragment: Any,
    budget: int,
    *,
    serialize_json: bool = False,
) -> str:
    if fragment is None or budget <= 0 or len(current) >= _MAX_STREAM_TOOL_FIELD_CHARS:
        return current
    fragment = _stream_tool_fragment(fragment, serialize_json = serialize_json)
    if fragment is None:
        return current
    remaining = min(_MAX_STREAM_TOOL_FIELD_CHARS - len(current), budget)
    return current + fragment[:remaining]


def _merge_stream_tool_name(current: str, fragment: Any, budget: int) -> str:
    fragment = _stream_tool_fragment(fragment)
    if fragment is None:
        return current
    if fragment.startswith(current):
        limit = min(_MAX_STREAM_TOOL_FIELD_CHARS, len(current) + max(0, budget))
        return fragment[:limit]
    return _append_stream_tool_field(current, fragment, budget)


def _stream_tool_call_is_complete(state: _OpenAIStreamToolCall) -> bool:
    if not state.name or not state.arguments:
        return False
    try:
        arguments = json.loads(state.arguments)
    except (TypeError, ValueError):
        return False
    return isinstance(arguments, (dict, list))


def _stream_tool_call_preview(state: _OpenAIStreamToolCall) -> str:
    name = state.name or "<unknown>"
    if len(name) > 500:
        name = name[:497] + "..."
    if not state.arguments:
        return f"Tool call: {name}"
    arguments = state.arguments
    if len(arguments) > 500:
        arguments = arguments[:497] + "..."
    return f"Tool call: {name}({arguments})"


def _append_stream_tool_previews(
    entry: ApiMonitorEntry, states: list[_OpenAIStreamToolCall]
) -> None:
    if not states:
        return
    text = "\n".join(_stream_tool_call_preview(state) for state in states)
    if entry.reply and not entry.reply.endswith("\n"):
        text = "\n" + text
    entry.reply = _trim(entry.reply + text, _MAX_REPLY_CHARS)


def _stream_tool_call_id(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return None
    if len(value) <= _MAX_STREAM_TOOL_FIELD_CHARS:
        return value
    return "sha256:" + hashlib.sha256(value.encode("utf-8", errors = "replace")).hexdigest()


unsaved_reply: ContextVar[bool] = ContextVar("api_monitor_unsaved_reply", default = False)
# Its reply is saved only when the run succeeds.
saved_when_done: ContextVar[bool] = ContextVar("api_monitor_saved_when_done", default = False)
REPLY_SAVED_HEADER = "x-unsloth-reply-saved"


def _rough_tokens(text: str) -> int:
    plain = len(text.encode("ascii", "ignore"))
    return len(text) - plain + (plain + 3) // 4


@dataclass
class ApiMonitorEntry:
    id: str
    endpoint: str
    method: str
    model: str
    prompt: str
    status: str
    started_at: float
    updated_at: float
    # Attribution only; on a shared row it does not restrict visibility.
    subject: Optional[str] = None
    # Usernames are reusable and rows outlive accounts; the immutable account id fences off replacements.
    account_id: str = field(default_factory = current_account_id)
    api_key_id: Optional[int] = field(default_factory = lambda: current_account().key_id)
    in_app: bool = field(
        default_factory = lambda: (
            unsaved_reply.get() or (current_account().via_api_key and not saved_when_done.get())
        )
    )
    saved_when_done: bool = field(default_factory = saved_when_done.get)
    provider_id: Optional[str] = None
    provider_model: Optional[str] = None
    cache_write_hour_tokens: Optional[int] = None
    largest_prompt_tokens: Optional[int] = None
    fast: bool = False
    # True for sk-unsloth callers only: the panel auto-opens on these.
    via_api_key: bool = False
    started_monotonic: float = 0.0
    finished_monotonic: Optional[float] = None
    reply: str = ""
    finished_at: Optional[float] = None
    context_length: Optional[int] = None
    # Server that answered, as GET /monitor names it; `model` may be an alias.
    server_model: Optional[str] = None
    generates_text: bool = True
    prompt_tokens: Optional[int] = None
    uncached_prompt_tokens: Optional[int] = None
    cached_prompt_tokens: Optional[int] = None
    cache_creation_prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    total_tokens_authoritative: bool = False
    error: Optional[str] = None
    # "request" or "lifecycle" (model load/unload, shared).
    kind: str = "request"
    event: Optional[str] = None
    reason: Optional[str] = None
    shared: bool = False
    # 0-100 for a running download row.
    progress: Optional[float] = None
    running_phase: Optional[str] = None
    prompt_progress_total: Optional[int] = None
    prompt_progress_processed: Optional[int] = None
    prompt_progress_cached: Optional[int] = None
    prompt_progress_time_ms: Optional[float] = None
    first_token_monotonic: Optional[float] = None
    predicted_n: Optional[int] = None
    prior_tokens: int = 0
    terminal_only: bool = False
    # Several outputs: engine counters and usage are per output, so only deltas cover them all.
    many_outputs: bool = False

    # Tool cards count for TTFT but not the token-rate clock.
    first_decode_monotonic: Optional[float] = None
    stream_deltas: int = 0
    prompt_ms: Optional[float] = None
    tok_per_sec: Optional[float] = None
    prompt_tok_per_sec: Optional[float] = None
    # Set only from engine timings, so its presence marks a rateable row.
    decode_ms: Optional[float] = None
    # The engine's in-flight rate; stream_deltas spans tool rounds and misses unstreamed tokens.
    live_engine_tok_per_sec: Optional[float] = None
    engine_live_rate: bool = False
    engine_prompt_tokens: int = 0
    engine_output_tokens: int = 0
    stop_reason: Optional[str] = None
    # An n > 1 stream reports each choice in its own chunk. Not serialized.
    stop_reasons_seen: set[str] = field(default_factory = set)
    openai_stream_tool_calls: list[_OpenAIStreamToolCall] = field(default_factory = list)
    openai_stream_last_tool_indexes: dict[int, int] = field(default_factory = dict)
    openai_stream_last_segment_was_tool: bool = False
    prompt_complete: bool = True
    # Capture attribution before a rename or a terminal callback on a worker.
    energy_key: Optional[tuple[str, str]] = field(default = None, repr = False)
    authenticated_usage: bool = field(default = False, repr = False)

    def _is_counted(self) -> bool:
        return (
            self.via_api_key is True
            or self.in_app
            or (self.saved_when_done and self.status != "completed")
        )

    def _spent(self) -> tuple[int, int, int]:
        prompt, output = self.prompt_tokens or 0, self.completion_tokens or 0
        total = self.total_tokens or 0
        cut_short = self.completion_tokens is None or self.status != "completed"
        if (
            not cut_short
            or self.total_tokens_authoritative
            or not self.stream_deltas
            or "/audio/" in self.endpoint
        ):
            return prompt, output, total
        output = max(
            output,
            self.engine_output_tokens or max(self.stream_deltas, _rough_tokens(self.reply)),
        )
        prompt = (
            prompt
            or self.engine_prompt_tokens
            or self.prompt_progress_total
            or _rough_tokens(self.prompt)
        )
        return prompt, output, max(total, prompt + output)

    def _live_rate(self) -> Optional[float]:
        if self.status != "running":
            return None
        if self.live_engine_tok_per_sec is not None:
            return self.live_engine_tok_per_sec
        if (
            not self.engine_live_rate
            and self.first_decode_monotonic is not None
            and self.stream_deltas > 1
        ):
            gen_s = time.monotonic() - self.first_decode_monotonic
            if gen_s > 0.25:
                return (self.stream_deltas - 1) / gen_s
        return None

    def _final_rate(self) -> Optional[float]:
        # A one-token reply has no decode interval; any other explicit zero blocks the fallback.
        if self.completion_tokens == 1 and self.tok_per_sec == 0:
            return None
        if (
            self.tok_per_sec is None
            and self.completion_tokens
            and self.completion_tokens > 1
            and self.finished_monotonic is not None
            and self.first_decode_monotonic is not None
        ):
            gen_s = self.finished_monotonic - self.first_decode_monotonic
            if gen_s > 0.05:
                return (self.completion_tokens - 1) / gen_s
        return self.tok_per_sec

    def _decode_span(self, now: float) -> Optional[tuple[float, float, float]]:
        rate = self._live_rate() if self.status == "running" else self._final_rate()
        end = now if self.finished_monotonic is None else self.finished_monotonic
        start = self.first_decode_monotonic
        if self.decode_ms is not None and self.finished_monotonic is not None:
            start = end - self.decode_ms / 1000
        return None if not rate or start is None else (start, end, rate)

    def snapshot(
        self,
        *,
        include_details: bool = True,
        include_prompt: bool = True,
        attributed: bool = True,
    ) -> dict[str, Any]:
        duration_ms = None
        if self.finished_monotonic is not None:
            duration_ms = max(
                0,
                int((self.finished_monotonic - self.started_monotonic) * 1000),
            )
        elif self.finished_at is not None:
            duration_ms = max(0, int((self.finished_at - self.started_at) * 1000))
        context_usage = None
        if self.total_tokens is not None and self.context_length:
            context_usage = min(1.0, max(0.0, self.total_tokens / self.context_length))
        ttft_ms = None
        if self.first_token_monotonic is not None:
            # prompt_ms excludes queue time, so it cannot stand in here.
            ttft_ms = max(0, int((self.first_token_monotonic - self.started_monotonic) * 1000))
        live_tok_per_sec = self._live_rate()
        tok_per_sec = self._final_rate()
        prompt_progress = None
        if self.prompt_progress_processed is not None:
            percent = None
            if self.prompt_progress_total is not None and self.prompt_progress_total > 0:
                percent = min(
                    100.0,
                    max(
                        0.0,
                        self.prompt_progress_processed / self.prompt_progress_total * 100.0,
                    ),
                )
            prompt_progress = {
                "total": self.prompt_progress_total,
                "processed": self.prompt_progress_processed,
                "cached": self.prompt_progress_cached,
                "time_ms": (
                    round(self.prompt_progress_time_ms, 2)
                    if self.prompt_progress_time_ms is not None
                    else None
                ),
                "percent": round(percent, 1) if percent is not None else None,
            }
        payload = {
            "id": self.id,
            "endpoint": self.endpoint,
            "method": self.method,
            "model": self.model,
            "server_model": self.server_model,
            "generates_text": self.generates_text,
            # Shared rows reach unrelated subjects and auto-open the overlay, so only attributed callers see it
            "via_api_key": self.via_api_key and attributed,
            "prompt_preview": _trim(self.prompt, _PREVIEW_CHARS),
            "reply_preview": _trim(self.reply, _PREVIEW_CHARS),
            "prompt_truncated": not self.prompt_complete or len(self.prompt) > _PREVIEW_CHARS,
            "reply_truncated": len(self.reply) > _PREVIEW_CHARS,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "duration_ms": duration_ms,
            "context_length": self.context_length,
            "context_usage": context_usage,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "error": self.error,
            "kind": self.kind,
            "event": self.event,
            "reason": self.reason,
            "progress": self.progress,
            "running_phase": self.running_phase,
            "prompt_progress": prompt_progress,
            "ttft_ms": ttft_ms,
            "tok_per_sec": round(tok_per_sec, 2) if tok_per_sec is not None else None,
            "prompt_tok_per_sec": (
                round(self.prompt_tok_per_sec, 2) if self.prompt_tok_per_sec is not None else None
            ),
            # Engine decode span, not the streamed window, which reasoning tokens inflate.
            "decode_ms": int(self.decode_ms) if self.decode_ms is not None else None,
            "live_tok_per_sec": (
                round(live_tok_per_sec, 2) if live_tok_per_sec is not None else None
            ),
            "live_completion_tokens": (
                (self.predicted_n if self.predicted_n is not None else self.stream_deltas or None)
                if self.status == "running"
                else None
            ),
            "stop_reason": self.stop_reason,
        }
        if include_details:
            if include_prompt and self.prompt_complete:
                payload["prompt"] = self.prompt
            payload["reply"] = self.reply
        return payload


def _busy_rate(spans: list[Optional[tuple[float, float, float]]], since: float) -> float:
    clipped = sorted((max(s[0], since), s[1], s[2]) for s in spans if s and s[1] > since)
    tokens = busy = 0.0
    reached = since
    for start, end, rate in clipped:
        tokens += rate * max(0.0, end - start)
        busy += max(0.0, end - max(start, reached))
        reached = max(reached, end)
    return round(tokens / busy, 2) if busy > 0 else 0.0


@dataclass(frozen = True, slots = True)
class _Finished:
    id: str
    account_id: str
    subject: Optional[str]
    model: str
    started: float
    ended: float
    tokens: Optional[int]
    # What activity() reported as live, so the rate gets no jump at the end. None: never counted.
    counted: Optional[int]
    completed: bool


class ApiMonitor:
    def __init__(
        self,
        max_entries: int = _MAX_ENTRIES,
        *,
        enabled: bool = True,
        terminal_callback: Optional[TerminalCallback] = None,
    ):
        self._entries: deque[ApiMonitorEntry] = deque()
        self._finished: deque[_Finished] = deque()
        self._dropped_before = 0.0
        # Shared rows one subject cleared: deleting would erase another caller's history.
        self._hidden_shared: dict[tuple[str, str], set[str]] = {}
        self._energy: dict[tuple[str, str], _EnergyBuffer] = {}
        self._energy_waiters: set[threading.Event] = set()
        self._expiry_loop: Optional[asyncio.AbstractEventLoop] = None
        self._max_entries = max(0, max_entries)
        self._lock = threading.Lock()
        self._callback_condition = threading.Condition(self._lock)
        self._enabled = enabled
        self._terminal_callback = terminal_callback
        self._terminal_callback_leases: dict[str, TerminalCallback] = {}
        self._terminal_callbacks_inflight: dict[Optional[str], int] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def acquire_terminal_callback(self, callback: TerminalCallback) -> str:
        """Only the newest live lease is notified, so overlapping lifespans don't write duplicate receipts."""
        lease = uuid.uuid4().hex
        with self._lock:
            self._terminal_callback_leases[lease] = callback
        return lease

    def release_terminal_callback(self, lease: str) -> None:
        with self._callback_condition:
            self._terminal_callback_leases.pop(lease, None)
            # Wait out in-flight notifications before the owner drains and stops the writer.
            while self._terminal_callbacks_inflight.get(lease, 0):
                self._callback_condition.wait()

    def _terminal_callback_locked(self) -> tuple[Optional[str], Optional[TerminalCallback]]:
        if self._terminal_callback_leases:
            lease = next(reversed(self._terminal_callback_leases))
            return lease, self._terminal_callback_leases[lease]
        return None, self._terminal_callback

    def start(
        self,
        *,
        endpoint: str,
        method: str,
        model: str,
        prompt: str,
        context_length: Optional[int] = None,
        subject: Optional[str] = None,
        via_api_key: bool = False,
        provider_id: Optional[str] = None,
        provider_model: Optional[str] = None,
        server_model: Optional[str] = None,
        generates_text: bool = True,
    ) -> str:
        if not self._enabled:
            return ""
        now = time.time()
        account = current_account()
        entry = ApiMonitorEntry(
            id = f"apireq_{uuid.uuid4().hex}",
            endpoint = endpoint,
            method = method,
            # str(): a raw JSON body can carry any type, and a non-string breaks the UI.
            model = str(model) if model else "default",
            prompt = prompt or "",
            status = "running",
            started_at = now,
            updated_at = now,
            subject = subject,
            energy_key = _energy_key(subject),
            # Background and keyless calls inherit an owner ID without authenticating.
            # Capture only the decision at start; callbacks may run in another context.
            authenticated_usage = account.credential_gen is not None and subject == account.username,
            via_api_key = via_api_key,
            provider_id = provider_id,
            provider_model = provider_model,
            started_monotonic = time.monotonic(),
            context_length = context_length,
            server_model = server_model,
            generates_text = generates_text,
        )
        with self._lock:
            self._entries.appendleft(entry)
            for wakeup in self._energy_waiters:
                if not wakeup.is_set():
                    wakeup.set()
            self._trim_terminal_locked()
            remaining = _MAX_PROMPT_BYTES
            for retained in self._entries:
                if not retained.prompt_complete or len(retained.prompt) <= _PREVIEW_CHARS:
                    continue
                prompt_bytes = sys.getsizeof(retained.prompt)
                if prompt_bytes <= remaining:
                    remaining -= prompt_bytes
                else:
                    retained.prompt = _trim(retained.prompt, _PREVIEW_CHARS)
                    retained.prompt_complete = False
        return entry.id

    def record_lifecycle(
        self,
        *,
        event: str,
        model: str,
        reason: Optional[str] = None,
        running: bool = False,
        via_api_key: bool = False,
        subject: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> str:
        """Pass subject whenever via_api_key is set, or attribution reaches nobody."""
        if not self._enabled:
            return ""
        now = time.time()
        entry = ApiMonitorEntry(
            id = f"apievt_{uuid.uuid4().hex[:12]}",
            endpoint = f"model.{event}",
            method = "",
            model = model or "default",
            prompt = "",
            status = "running" if running else "completed",
            started_at = now,
            updated_at = now,
            started_monotonic = time.monotonic(),
            finished_at = None if running else now,
            finished_monotonic = None if running else time.monotonic(),
            kind = "lifecycle",
            event = event,
            reason = reason,
            shared = True,
            # Refused switches skip api_monitor.start, so this row is the sole trace.
            via_api_key = via_api_key,
            subject = subject,
            account_id = account_id or current_account_id(),
        )
        with self._lock:
            self._entries.appendleft(entry)
            self._trim_terminal_locked()
        return entry.id

    def relabel(self, entry_id: Optional[str], model: str) -> None:
        if not entry_id or not model:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is not None:
                entry.model = model
                _advance_updated_at(entry)

    def set_progress(self, entry_id: Optional[str], progress: Optional[float]) -> None:
        if not entry_id or progress is None:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is not None and entry.status == "running":
                entry.progress = min(100.0, max(0.0, float(progress)))
                _advance_updated_at(entry)

    def set_prompt_progress(
        self,
        entry_id: Optional[str],
        *,
        total: Any = None,
        processed: Any = None,
        cached: Any = None,
        time_ms: Any = None,
    ) -> None:
        if not entry_id:
            return
        total = _token_count_or_none(total)
        processed = _token_count_or_none(processed)
        cached = _token_count_or_none(cached)
        time_ms = _finite_float_or_none(time_ms)
        if processed is None:
            return
        if total is not None and total > 0:
            processed = min(processed, total)
        if cached is not None:
            cached = min(cached, processed)
        if time_ms is not None and time_ms < 0:
            time_ms = None
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.status != "running" or entry.kind != "request":
                return
            if entry.running_phase != "prompt_processing":
                entry.live_engine_tok_per_sec = None
                entry.prior_tokens = entry.predicted_n or 0
                entry.prompt_progress_total = None
                entry.prompt_progress_processed = None
                entry.prompt_progress_cached = None
                entry.prompt_progress_time_ms = None
            entry.running_phase = "prompt_processing"
            if total is not None:
                entry.prompt_progress_total = total
            entry.prompt_progress_processed = processed
            if cached is not None:
                entry.prompt_progress_cached = cached
            if time_ms is not None:
                entry.prompt_progress_time_ms = time_ms
            _advance_updated_at(entry)

    def expect_terminal_usage(self, entry_id: Optional[str]) -> None:
        if entry_id:
            with self._lock:
                entry = self._find_locked(entry_id)
                if entry is not None:
                    entry.terminal_only = True

    def expect_many_outputs(self, entry_id: Optional[str]) -> None:
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is not None:
                entry.many_outputs = True

    def set_server(
        self, entry_id: Optional[str], server_model: Optional[str], context_length: Optional[int]
    ) -> None:
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is not None and entry.status == "running":
                entry.server_model = server_model
                if context_length:
                    entry.context_length = context_length
                _advance_updated_at(entry)

    def set_running_phase(self, entry_id: Optional[str], phase: Optional[str]) -> None:
        if not entry_id or phase not in ("prompt_processing", "token_generation"):
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.status != "running" or entry.kind != "request":
                return
            if phase == "token_generation" and entry.first_token_monotonic is None:
                # Non-streaming replies send no deltas; the engine's token phase marks the first token.
                entry.first_token_monotonic = time.monotonic()
            entry.running_phase = phase
            _advance_updated_at(entry)

    def discard(self, entry_id: Optional[str]) -> None:
        if not entry_id:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is not None:
                self._entries.remove(entry)
                if entry.finished_at is not None:
                    self._finished = deque(r for r in self._finished if r.id != entry_id)

    def append_reply(
        self,
        entry_id: Optional[str],
        text: str,
        *,
        stamp_first_token: bool = True,
        separate_from_openai_tool: bool = False,
    ) -> None:
        if not entry_id or not text:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.finished_at is not None:
                return
            if separate_from_openai_tool and entry.openai_stream_last_segment_was_tool:
                if entry.reply and not entry.reply.endswith("\n"):
                    text = "\n" + text
                entry.openai_stream_last_segment_was_tool = False
            # Only a streaming delta stamps TTFT; a full-response append is end-to-end latency.
            if stamp_first_token:
                entry.running_phase = "token_generation"
                now = time.monotonic()
                if entry.first_token_monotonic is None:
                    entry.first_token_monotonic = now
                if entry.first_decode_monotonic is None:
                    entry.first_decode_monotonic = now
                entry.stream_deltas += 1
            # A reply exactly at the cap still needs one append to add the "..." marker.
            if len(entry.reply) >= _MAX_REPLY_CHARS:
                if not entry.reply.endswith("..."):
                    entry.reply = _trim(entry.reply + text, _MAX_REPLY_CHARS)
                _advance_updated_at(entry)
                return
            entry.reply = _trim(entry.reply + text, _MAX_REPLY_CHARS)
            _advance_updated_at(entry)

    def accumulate_openai_tool_call(
        self,
        entry_id: Optional[str],
        *,
        choice_index: int,
        tool_index: Optional[int],
        tool_index_explicit: bool = True,
        call_id: Optional[str],
        name_fragment: Any,
        arguments_fragment: Any,
    ) -> None:
        if not entry_id:
            return
        call_id = _stream_tool_call_id(call_id)
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.finished_at is not None:
                return
            same_choice = [
                state
                for state in entry.openai_stream_tool_calls
                if state.choice_index == choice_index
            ]
            if tool_index is None:
                tool_index = entry.openai_stream_last_tool_indexes.get(choice_index, 0)
            state = None
            same_index = [
                candidate for candidate in same_choice if candidate.tool_index == tool_index
            ]
            if tool_index_explicit:
                state = next(
                    (
                        candidate
                        for candidate in reversed(same_index)
                        if candidate.call_id == call_id
                    ),
                    None,
                )
                if state is None and call_id is not None:
                    state = next(
                        (
                            candidate
                            for candidate in reversed(same_index)
                            if candidate.call_id is None
                        ),
                        None,
                    )
            elif call_id is not None:
                state = next(
                    (
                        candidate
                        for candidate in reversed(same_choice)
                        if candidate.call_id == call_id
                    ),
                    None,
                )
            if state is None and call_id is None:
                state = same_index[-1] if same_index else None
            if state is None:
                pending_chars = sum(
                    len(candidate.name) + len(candidate.arguments)
                    for candidate in entry.openai_stream_tool_calls
                )
                if (
                    len(entry.openai_stream_tool_calls) >= _MAX_STREAM_TOOL_CALLS
                    or pending_chars >= _MAX_REPLY_CHARS
                ):
                    return
                state = _OpenAIStreamToolCall(
                    choice_index = choice_index,
                    tool_index = tool_index,
                    call_id = call_id,
                )
                entry.openai_stream_tool_calls.append(state)
            elif call_id is not None and state.call_id is None:
                state.call_id = call_id
            entry.openai_stream_last_tool_indexes[choice_index] = tool_index
            pending_chars = sum(
                len(candidate.name) + len(candidate.arguments)
                for candidate in entry.openai_stream_tool_calls
            )
            budget = _MAX_REPLY_CHARS - pending_chars
            previous_name_length = len(state.name)
            state.name = _merge_stream_tool_name(state.name, name_fragment, budget)
            budget -= len(state.name) - previous_name_length
            state.arguments = _append_stream_tool_field(
                state.arguments,
                arguments_fragment,
                budget,
                serialize_json = True,
            )
            entry.running_phase = "token_generation"
            now = time.monotonic()
            if entry.first_token_monotonic is None:
                entry.first_token_monotonic = now
            if entry.first_decode_monotonic is None:
                entry.first_decode_monotonic = now
            if entry.status == "running":
                entry.stream_deltas += 1
            _advance_updated_at(entry)

    def take_openai_tool_calls(
        self,
        entry_id: Optional[str],
        *,
        choice_index: Optional[int] = None,
        completed_only: bool = False,
    ) -> tuple[list[tuple[str, str]], bool]:
        if not entry_id:
            return [], False
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.finished_at is not None:
                return [], False
            selected = [
                state
                for state in entry.openai_stream_tool_calls
                if (choice_index is None or state.choice_index == choice_index)
                and (not completed_only or _stream_tool_call_is_complete(state))
            ]
            if not selected:
                return [], False
            separate = bool(entry.reply) and not entry.reply.endswith("\n")
            entry.openai_stream_last_segment_was_tool = True
            selected_ids = {id(state) for state in selected}
            entry.openai_stream_tool_calls = [
                state for state in entry.openai_stream_tool_calls if id(state) not in selected_ids
            ]
            remaining_indexes = {
                state.choice_index: state.tool_index for state in entry.openai_stream_tool_calls
            }
            if choice_index is None:
                entry.openai_stream_last_tool_indexes = remaining_indexes
            elif choice_index not in remaining_indexes:
                entry.openai_stream_last_tool_indexes.pop(choice_index, None)
            else:
                entry.openai_stream_last_tool_indexes[choice_index] = remaining_indexes[
                    choice_index
                ]
            _advance_updated_at(entry)
            return [(state.name, state.arguments) for state in selected], separate

    def mark_first_token(
        self,
        entry_id: Optional[str],
        *,
        decoded: bool = True,
    ) -> None:
        """decoded=False is output the model didn't generate: starts TTFT, not the token-rate clock."""
        if not entry_id:
            return
        now = time.monotonic()
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            if entry.first_token_monotonic is None:
                entry.first_token_monotonic = now
            if decoded and entry.first_decode_monotonic is None:
                entry.first_decode_monotonic = now
            # Reasoning deltas skip append_reply.
            if decoded and entry.status == "running":
                entry.stream_deltas += 1
            entry.running_phase = "token_generation" if decoded else None

    def set_reply(self, entry_id: Optional[str], text: str) -> None:
        if not entry_id:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            entry.reply = _trim(text, _MAX_REPLY_CHARS)
            _advance_updated_at(entry)

    def set_perf(
        self,
        entry_id: Optional[str],
        *,
        tok_per_sec: Optional[float] = None,
        prompt_tok_per_sec: Optional[float] = None,
        prompt_ms: Optional[float] = None,
        decode_ms: Optional[float] = None,
        predicted_n: Optional[int] = None,
        stop_reason: Optional[str] = None,
        engine_prompt_tokens: Any = None,
        engine_output_tokens: Any = None,
    ) -> None:
        if not entry_id:
            return
        # Coerce before locking: a raise here would truncate the streamed response.
        tok_per_sec = _finite_float_or_none(tok_per_sec)
        prompt_tok_per_sec = _finite_float_or_none(prompt_tok_per_sec)
        prompt_ms = _finite_float_or_none(prompt_ms)
        decode_ms = _finite_float_or_none(decode_ms)
        engine_prompt_tokens = _token_count_or_none(engine_prompt_tokens) or 0
        engine_output_tokens = _token_count_or_none(engine_output_tokens) or 0
        predicted_n = _token_count_or_none(predicted_n) if type(predicted_n) is int else None
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            # A terminal-only reply relays its final timings while still running: a total, not a live count.
            live = not (entry.terminal_only or entry.many_outputs)
            if predicted_n and live and entry.status == "running":
                entry.predicted_n = max(entry.predicted_n or 0, entry.prior_tokens + predicted_n)
                if predicted_n == 1 and entry.first_token_monotonic is None:
                    entry.first_token_monotonic = time.monotonic()
            if tok_per_sec is not None and tok_per_sec >= 0:
                entry.tok_per_sec = tok_per_sec
            if prompt_tok_per_sec is not None and prompt_tok_per_sec >= 0:
                entry.prompt_tok_per_sec = prompt_tok_per_sec
            if prompt_ms is not None:
                entry.prompt_ms = prompt_ms
            if decode_ms is not None and 0 <= decode_ms <= _MAX_DECODE_MS:
                entry.decode_ms = decode_ms
                if entry.status == "running" and tok_per_sec is not None and tok_per_sec >= 0:
                    entry.engine_live_rate = True
                    entry.live_engine_tok_per_sec = (
                        tok_per_sec if decode_ms >= _LIVE_RATE_MIN_MS else None
                    )
            entry.engine_prompt_tokens = max(entry.engine_prompt_tokens, engine_prompt_tokens)
            entry.engine_output_tokens = max(entry.engine_output_tokens, engine_output_tokens)
            if stop_reason is not None:
                entry.stop_reason = str(stop_reason)
            _advance_updated_at(entry)

    def note_stop_reason(self, entry_id: Optional[str], reason: Optional[str]) -> None:
        """Not published here: with n > 1 a later choice can disagree, so finish() resolves it."""
        if not entry_id or not reason:
            return
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            entry.stop_reasons_seen.add(str(reason))
            _advance_updated_at(entry)

    @staticmethod
    def _settle_stop_reason_locked(entry: ApiMonitorEntry, completed: bool) -> None:
        """Clearing here catches direct set_perf writers that ran before cancellation was stamped."""
        if not completed:
            entry.stop_reason = None
            return
        seen = entry.stop_reasons_seen
        if seen:
            entry.stop_reason = next(iter(seen)) if len(seen) == 1 else None

    def set_usage(
        self,
        entry_id: Optional[str],
        *,
        prompt_tokens: Optional[int] = None,
        included_cache_hits: Optional[int] = None,
        included_cache_writes: Optional[int] = None,
        included_hour_cache_writes: Optional[int] = None,
        largest_prompt_tokens: Optional[int] = None,
        fast: bool = False,
        uncached_prompt_tokens: Optional[int] = None,
        cached_prompt_tokens: Optional[int] = None,
        cache_creation_prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        context_length: Optional[int] = None,
    ) -> None:
        if not entry_id:
            return
        prompt_tokens = _token_count_or_none(prompt_tokens)
        uncached_prompt_tokens = _token_count_or_none(uncached_prompt_tokens)
        cached_prompt_tokens = _token_count_or_none(cached_prompt_tokens)
        cache_creation_prompt_tokens = _token_count_or_none(cache_creation_prompt_tokens)
        completion_tokens = _token_count_or_none(completion_tokens)
        total_tokens = _token_count_or_none(total_tokens)
        context_length = _token_count_or_none(context_length)
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.finished_at is not None:
                return
            # Anthropic deltas can omit fields or emit an all-zero usage placeholder.
            if uncached_prompt_tokens or cached_prompt_tokens or cache_creation_prompt_tokens:
                if uncached_prompt_tokens is not None:
                    entry.uncached_prompt_tokens = uncached_prompt_tokens
                if cached_prompt_tokens is not None:
                    entry.cached_prompt_tokens = cached_prompt_tokens
                if cache_creation_prompt_tokens is not None:
                    entry.cache_creation_prompt_tokens = cache_creation_prompt_tokens
                prompt_tokens = (
                    (entry.uncached_prompt_tokens or 0)
                    + (entry.cached_prompt_tokens or 0)
                    + (entry.cache_creation_prompt_tokens or 0)
                )
            if prompt_tokens is not None:
                entry.prompt_tokens = prompt_tokens
                if type(included_cache_hits) is int and 0 <= included_cache_hits <= prompt_tokens:
                    entry.cached_prompt_tokens = included_cache_hits
                if (
                    type(included_cache_writes) is int
                    and 0 < included_cache_writes <= prompt_tokens
                ):
                    entry.cache_creation_prompt_tokens = included_cache_writes
                    entry.cache_write_hour_tokens = _token_count_or_none(included_hour_cache_writes)
            entry.fast = entry.fast or fast
            if largest_prompt_tokens is not None:
                entry.largest_prompt_tokens = _token_count_or_none(largest_prompt_tokens)
            if completion_tokens is not None:
                entry.completion_tokens = completion_tokens
            if total_tokens is not None:
                entry.total_tokens = total_tokens
                entry.total_tokens_authoritative = True
            elif not entry.total_tokens_authoritative and (
                prompt_tokens is not None or completion_tokens is not None
            ):
                # A later partial chunk must not overwrite a provider total.
                entry.total_tokens = (entry.prompt_tokens or 0) + (entry.completion_tokens or 0)
            if context_length is not None:
                entry.context_length = context_length
            _advance_updated_at(entry)

    def finish(
        self,
        entry_id: Optional[str],
        status: str = "completed",
    ) -> None:
        if not entry_id:
            return
        notification = None
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            # Idempotent: a second call (e.g. [DONE] after finally) must not move finished_*.
            if entry.finished_at is not None:
                return
            _append_stream_tool_previews(entry, entry.openai_stream_tool_calls)
            entry.openai_stream_tool_calls.clear()
            entry.openai_stream_last_tool_indexes.clear()
            entry.openai_stream_last_segment_was_tool = False
            self._settle_stop_reason_locked(entry, status == "completed")
            now = time.time()
            entry.status = status
            _advance_updated_at(entry, now)
            entry.finished_at = now
            entry.finished_monotonic = time.monotonic()
            self._entries.remove(entry)
            self._entries.appendleft(entry)
            self._trim_terminal_locked()
            self._energy_completed_locked(entry)
            notification = self._terminal_notification_locked(entry)
        self._notify_terminal(notification)

    def fail_open(self, entry_id: Optional[str], error: str) -> None:
        """Unlike fail, never stamps an error onto a finished request."""
        if not entry_id:
            return
        notification = None
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or entry.finished_at is not None:
                return
            self._fail_locked(entry, error)
            notification = self._terminal_notification_locked(entry)
        self._notify_terminal(notification)

    def fail(self, entry_id: Optional[str], error: str) -> None:
        if not entry_id:
            return
        notification = None
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return
            if entry.finished_at is not None:
                if error:
                    entry.error = _trim(error, 1000)
                    _advance_updated_at(entry)
                return
            self._fail_locked(entry, error)
            notification = self._terminal_notification_locked(entry)
        self._notify_terminal(notification)

    def _fail_locked(self, entry: ApiMonitorEntry, error: str) -> None:
        _append_stream_tool_previews(entry, entry.openai_stream_tool_calls)
        entry.openai_stream_tool_calls.clear()
        entry.openai_stream_last_tool_indexes.clear()
        entry.openai_stream_last_segment_was_tool = False
        self._settle_stop_reason_locked(entry, False)
        now = time.time()
        entry.status = "error"
        entry.error = _trim(error, 1000)
        _advance_updated_at(entry, now)
        entry.finished_at = now
        entry.finished_monotonic = time.monotonic()
        self._entries.remove(entry)
        self._entries.appendleft(entry)
        self._trim_terminal_locked()
        self._energy_completed_locked(entry)

    def _energy_completed_locked(self, entry: ApiMonitorEntry) -> None:
        if not self._energy or entry.kind != "request":
            return
        now = time.monotonic()
        for key in (entry.energy_key, _HOST_ENERGY):
            if key == _HOST_ENERGY and not entry.authenticated_usage:
                continue
            if key != _HOST_ENERGY and not entry.generates_text:
                continue
            stream = self._energy.get(key) if key else None
            if stream is not None and stream.expires > now:
                stream.sequence += 1
                stream.rows.append(_energy_row(entry, host = key == _HOST_ENERGY))

    def arm_energy_idle(self, wakeup: threading.Event) -> bool:
        """Check all running requests and arm the next start atomically."""
        with self._lock:
            if not self._enabled:
                return False
            self._energy_waiters.add(wakeup)
            wakeup.clear()
            return not any(
                row.kind == "request" and row.status == "running" for row in self._entries
            )

    def release_energy_idle(self, wakeup: threading.Event) -> None:
        with self._lock:
            self._energy_waiters.discard(wakeup)

    def schedule_energy_expiry(self, loop: asyncio.AbstractEventLoop) -> None:
        """One sweep per monitor, independent of the number of tabs polling."""
        with self._lock:
            if not self._energy or self._expiry_loop is loop:
                return
            if self._expiry_loop is not None and not self._expiry_loop.is_closed():
                return
            self._expiry_loop = loop

        def sweep() -> None:
            with self._lock:
                now = time.monotonic()
                expired = [key for key, stream in self._energy.items() if stream.expires <= now]
                for key in expired:
                    del self._energy[key]
                if not self._energy:
                    self._expiry_loop = None
                    return
                next_expiry = min(stream.expires for stream in self._energy.values())
            loop.call_later(max(5, next_expiry - now), sweep)

        loop.call_later(_ENERGY_TTL, sweep)

    def energy_snapshot(
        self,
        subject: str,
        after: Optional[str] = None,
    ) -> dict:
        """Return completions since the last poll and all still-active requests."""
        snapshot = self._energy_snapshot(_energy_key(subject), after, notify_edits = True)
        # Completions are shared with the internal collector. Copy only the
        # public fields, outside the lock, without mutating retained events.
        fields = ("id", "started_at", "finished_at", "status")
        # Older clients would price a lower bound as the final token count.
        snapshot["entries"] = [
            {
                **{k: row[k] for k in fields},
                "completion_tokens": None
                if row.get("partial_tokens")
                else row["completion_tokens"],
            }
            for row in snapshot["entries"]
        ]
        return snapshot

    def account_energy_snapshot(
        self,
        subject: str,
        after: Optional[str] = None,
    ) -> dict:
        """In-process account sampler. Consumed completions retain their price."""
        snapshot = self._energy_snapshot(_energy_key(subject), after)
        # Background and keyless calls can share the owner's monitor key.
        # Filter both active and completed requests *after* reading the shared
        # cursor, so a buffer overrun is still reported and never hidden.
        snapshot["entries"] = [row for row in snapshot["entries"] if "unattributed" not in row]
        return snapshot

    def host_energy_snapshot(self, after: Optional[str] = None) -> dict:
        """In-process host sampler only. Never return this cross-account feed to a client."""
        return self._energy_snapshot(_HOST_ENERGY, after)

    def _energy_snapshot(
        self,
        key: Optional[tuple[str, str]],
        after: Optional[str],
        *,
        notify_edits: bool = False,
    ) -> dict:
        with self._lock:
            result = dict(
                server_time = time.time(),
                logging_enabled = self._enabled,
                entries = [],
                partial = False,
                cursor = None,
            )
            if not self._enabled or key is None:
                return result
            now = time.monotonic()
            host = key == _HOST_ENERGY
            stream = self._energy.get(key)
            if stream is None or stream.expires <= now:
                capacity = _HOST_ENERGY_CAPACITY if host else _ENERGY_CAPACITY
                stream = self._energy[key] = _EnergyBuffer(
                    now + _ENERGY_TTL, deque(maxlen = capacity)
                )
            stream.expires = now + _ENERGY_TTL
            if after is not None:
                result["entries"], result["partial"] = stream.read(after, notify_edits = notify_edits)
            result["entries"].extend(
                _energy_row(row, host = host)
                for row in self._entries
                if row.kind == "request"
                and row.status == "running"
                and (
                    row.authenticated_usage
                    if host
                    else row.generates_text and row.energy_key == key
                )
            )
            result["cursor"] = f"{stream.epoch}.{stream.sequence}"
            if stream.edits:
                result["cursor"] += f".{stream.edits}"
            return result

    def _terminal_notification_locked(
        self, entry: ApiMonitorEntry
    ) -> Optional[tuple[Optional[str], TerminalCallback, ApiUsageReceipt]]:
        if (
            self._max_entries
            and entry.kind == "request"
            and entry.generates_text
            and entry.finished_monotonic is not None
        ):
            self._expire_activity(entry.finished_monotonic)
            if len(self._finished) >= _ACTIVITY_LIMIT:
                self._dropped_before = self._finished.popleft().ended
            tokens = entry.completion_tokens
            if tokens is None:
                tokens = entry.predicted_n
            if entry.many_outputs and entry.stream_deltas:
                tokens = max(tokens or 0, entry.stream_deltas)
            if entry.predicted_n is not None:
                counted = tokens
            elif entry.stream_deltas:
                counted = entry.stream_deltas
            else:
                silent = entry.status != "completed" and tokens is None and not entry.terminal_only
                counted = 0 if silent else None
            self._finished.append(
                _Finished(
                    entry.id,
                    entry.account_id,
                    entry.subject,
                    canonical_api_model(entry.server_model or entry.model),
                    entry.started_monotonic,
                    entry.finished_monotonic,
                    tokens,
                    counted,
                    entry.status == "completed",
                )
            )
        callback_owner, callback = self._terminal_callback_locked()
        subject = canonical_api_subject(entry.subject)
        if (
            callback is None
            or entry.kind != "request"
            or not entry._is_counted()
            or not subject
            or entry.finished_at is None
        ):
            return None
        self._terminal_callbacks_inflight[callback_owner] = (
            self._terminal_callbacks_inflight.get(callback_owner, 0) + 1
        )
        prompt_tokens, completion_tokens, total_tokens = entry._spent()
        from_api = entry.via_api_key is True
        return (
            callback_owner,
            callback,
            ApiUsageReceipt(
                id = entry.id,
                subject = subject,
                endpoint = str(entry.endpoint)[:MAX_ENDPOINT_CHARS],
                model = canonical_api_model(entry.model),
                status = str(entry.status)[:MAX_STATUS_CHARS],
                prompt_tokens = prompt_tokens,
                completion_tokens = completion_tokens,
                total_tokens = total_tokens,
                created_at = int(entry.finished_at * 1000),
                kind = entry.kind,
                via_api_key = entry.via_api_key,
                cached_tokens = entry.cached_prompt_tokens,
                api_key_id = (entry.api_key_id or NO_API_KEY) if from_api else None,
                origin = None if from_api else APP,
                provider_id = entry.provider_id,
                cache_write_tokens = entry.cache_creation_prompt_tokens,
                cache_write_hour_tokens = entry.cache_write_hour_tokens,
                largest_prompt_tokens = entry.largest_prompt_tokens,
                fast = entry.fast,
                provider_model = entry.provider_model,
            ),
        )

    def _notify_terminal(
        self, notification: Optional[tuple[Optional[str], TerminalCallback, ApiUsageReceipt]]
    ) -> None:
        if notification is None:
            return
        callback_owner, callback, receipt = notification
        try:
            callback(receipt)
        except Exception:  # noqa: BLE001 - monitoring must never break inference.
            logger.warning("api_monitor.terminal_callback_failed", exc_info = True)
        finally:
            with self._callback_condition:
                remaining = self._terminal_callbacks_inflight.get(callback_owner, 0) - 1
                if remaining > 0:
                    self._terminal_callbacks_inflight[callback_owner] = remaining
                else:
                    self._terminal_callbacks_inflight.pop(callback_owner, None)
                self._callback_condition.notify_all()

    def _expire_activity(self, now: float) -> None:
        while self._finished and self._finished[0].ended < now - _ACTIVITY_SECONDS:
            self._finished.popleft()

    def activity(self, subject: str, window_seconds: int, since: Optional[float]) -> dict:
        window = min(_ACTIVITY_SECONDS, max(1, window_seconds))
        account = current_account_id()
        models = {}

        def row(model):
            if model not in models:
                models[model] = dict(
                    model = model,
                    completed = 0,
                    output_tokens = 0,
                    missing = 0,
                    live = 0,
                    settled = 0,
                    unmeasured = False,
                )
            return models[model]

        with self._lock:
            now = time.monotonic()
            self._expire_activity(now)
            start = now - window
            if (
                since is None
                or not max(self._dropped_before, now - _ACTIVITY_SECONDS) < since < now
            ):
                since = None
            for record in reversed(self._finished):
                if record.ended < min(start, since or now):
                    break
                if record.account_id != account or record.subject != subject:
                    continue
                item = row(record.model)
                if record.completed and record.ended >= start:
                    item["completed"] += 1
                    item["output_tokens"] += record.tokens or 0
                    item["missing"] += int(record.tokens is None)
                if since is not None and record.ended > since:
                    # A terminal-only total cannot be split across earlier polls.
                    settled = record.counted
                    if record.tokens is not None and (
                        record.started > since or (settled is None and record.started == since)
                    ):
                        settled = record.tokens
                    if settled is None:
                        item["unmeasured"] = True
                    else:
                        item["settled"] += settled
            for entry in self._entries:
                if (
                    entry.status != "running"
                    or entry.kind != "request"
                    or not entry.generates_text
                    or not self._visible(entry, subject)
                ):
                    continue
                item = row(canonical_api_model(entry.server_model or entry.model))
                # Only llama.cpp reports a counter. Other engines stream about a token per delta.
                live = entry.predicted_n if entry.predicted_n is not None else entry.stream_deltas
                if live or entry.predicted_n is not None:
                    item["live"] += live
                elif entry.terminal_only or entry.running_phase == "token_generation":
                    item["unmeasured"] = True
            return dict(
                sampled_at = now,
                since = since,
                window_seconds = window,
                truncated = self._dropped_before > 0 and self._dropped_before >= start,
                models = list(models.values()),
            )

    def snapshot(
        self,
        *,
        include_details: bool = True,
        subject: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            return [
                entry.snapshot(
                    include_details = include_details,
                    attributed = self._attributed(entry, subject),
                )
                for entry in self._entries
                if self._visible(entry, subject)
            ]

    def get(
        self,
        entry_id: str,
        *,
        subject: Optional[str] = None,
        include_prompt: bool = True,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None:
                return None
            if not self._visible(entry, subject):
                return None
            return entry.snapshot(
                include_details = True,
                include_prompt = include_prompt,
                attributed = self._attributed(entry, subject),
            )

    def generation_speed(self, seconds: float) -> Optional[float]:
        if not self._enabled:
            return None
        now = time.monotonic()
        with self._lock:
            spans = [entry._decode_span(now) for entry in self._entries if entry.kind == "request"]
        return _busy_rate(spans, now - seconds)

    def active_count(self, *, subject: Optional[str] = None) -> int:
        with self._lock:
            return sum(
                1
                for entry in self._entries
                if entry.status == "running"
                and entry.kind != "lifecycle"
                and self._attributed(entry, subject)
            )

    def clear(self, *, subject: Optional[str] = None) -> None:
        with self._lock:
            if subject is None:
                for key, stream in self._energy.items():
                    if key != _HOST_ENERGY:
                        stream.redact()
                self._entries.clear()
                self._finished.clear()
                self._dropped_before = 0.0
                self._hidden_shared.clear()
                return
            key = _energy_key(subject)
            if key and key in self._energy:
                self._energy[key].redact()
            account = current_account_id()
            self._finished = deque(
                r for r in self._finished if r.account_id != account or r.subject != subject
            )
            # A running shared row is a load in progress, not history, so it stays.
            hidden = self._hidden_shared.setdefault((account, subject), set())
            for entry in self._entries:
                if entry.shared and entry.status != "running":
                    hidden.add(entry.id)
            # Shared rows are never dropped; dropping an own running row loses the request.
            self._entries = deque(
                entry
                for entry in self._entries
                if entry.shared or not self._attributed(entry, subject) or entry.status == "running"
            )

    def remove(
        self,
        entry_id: str,
        *,
        subject: Optional[str] = None,
    ) -> str:
        with self._lock:
            entry = self._find_locked(entry_id)
            if entry is None or not self._visible(entry, subject):
                return "missing"
            if entry.status == "running":
                return "running"
            if entry.shared and subject is not None:
                self._hidden_shared.setdefault((current_account_id(), subject), set()).add(entry.id)
                return "removed"
            if not self._attributed(entry, subject):
                return "missing"
            if entry.energy_key and entry.energy_key in self._energy:
                self._energy[entry.energy_key].redact(entry.id)
            self._entries = deque(e for e in self._entries if e.id != entry_id)
            self._finished = deque(r for r in self._finished if r.id != entry_id)
            return "removed"

    def _visible(self, entry: ApiMonitorEntry, subject: Optional[str]) -> bool:
        if subject is None:
            return True
        if entry.shared:
            # Checked before ownership, so a clear also hides own shared rows.
            if entry.id in self._hidden_shared.get((current_account_id(), subject), ()):
                return False
            return _lifecycle_row_visible_to_caller(entry, subject)
        return entry.subject == subject and entry.account_id == current_account_id()

    def _attributed(self, entry: ApiMonitorEntry, subject: Optional[str]) -> bool:
        if subject is None:
            return True
        return entry.subject == subject and entry.account_id == current_account_id()

    def _find_locked(self, entry_id: str) -> Optional[ApiMonitorEntry]:
        for entry in self._entries:
            if entry.id == entry_id:
                return entry
        return None

    def _trim_terminal_locked(self) -> None:
        terminal_seen = 0
        kept: deque[ApiMonitorEntry] = deque()
        for entry in self._entries:
            if entry.status == "running":
                kept.append(entry)
                continue
            if terminal_seen < self._max_entries:
                kept.append(entry)
                terminal_seen += 1
        self._entries = kept
        # Keeps hidden sets bounded by the ring buffer.
        live = {entry.id for entry in kept}
        for key, hidden in list(self._hidden_shared.items()):
            hidden &= live
            if not hidden:
                del self._hidden_shared[key]


api_monitor = ApiMonitor(enabled = not _api_monitor_disabled())


def _lifecycle_row_visible_to_caller(entry: "ApiMonitorEntry", subject: str) -> bool:
    """Lifecycle rows may name a path inside the loading account's workspace, so visibility is limited."""
    if entry.kind != "lifecycle":
        return True
    if entry.account_id == current_account_id() and entry.subject in (None, subject):
        return True
    from utils.account_context import is_owner_context

    if is_owner_context():
        return True
    return False
