# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An account's optional token limit. Every model call is a ``ModelCall``: it refuses to start
once the limit is reached, and charges what the call used."""

from __future__ import annotations

import asyncio
import functools
import json
import math
import sqlite3
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import date, datetime, time as wall_time, timedelta
from time import monotonic
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Optional
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException

from auth.hashing import hash_password, verify_password
from core.scheduled_tasks.schedule import resolve_timezone
from loggers import get_logger
from storage import usage_cap_db as db
from storage.studio_db import connection
from utils.account_context import current_account, run_as
from utils.hf_endpoint import is_loopback_host
from utils.paths import studio_db_path

logger = get_logger(__name__)

LOCAL, CLOUD, EVERYTHING = "local", "cloud", "all"
PERIODS = ("daily", "weekly", "monthly")
COUNTINGS = ("all", "new")
MAX_CAP = 10**15
REACHED = "token_limit_reached"
MIN_PASSWORD_CHARS = 4

# How long an account without a limit goes unread; switching it on here takes effect at once.
_OFF_FOR_SECONDS = 5.0
_MEDIA_TOKENS = 1000
_MESSAGE_TOKENS = 4
_LONGEST_PLAIN_RUN = 4096

# One thread, in order: a tool loop's next check always sees what its last step used.
_ledger = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "usage-cap")
_off_until: dict[Any, float] = {}
_limited: set[Any] = set()
_extra_in_flight: Counter[str] = Counter()
_input_is_old: ContextVar[bool] = ContextVar("usage_cap_input_is_old", default = False)


@dataclass(frozen = True)
class _Reply:
    id: str
    began: float


_reply: ContextVar[Optional[_Reply]] = ContextVar("usage_cap_reply", default = None)


class WrongPassword(Exception):
    pass


class ExtraReplyUnavailable(Exception):
    pass


@dataclass(frozen = True)
class Plan:
    active: bool = False
    period: str = "daily"
    zone: str = "UTC"
    counting: str = "all"
    separate: bool = False
    total_cap: Optional[int] = None
    local_cap: Optional[int] = None
    cloud_cap: Optional[int] = None

    def caps(self) -> dict[str, Optional[int]]:
        if self.separate:
            return {LOCAL: self.local_cap, CLOUD: self.cloud_cap}
        return {EVERYTHING: self.total_cap}

    def window(self, now: float) -> tuple[datetime, datetime]:
        zone = resolve_timezone(self.zone)
        first = datetime.fromtimestamp(now, zone).date()
        if self.period == "weekly":
            first -= timedelta(days = first.weekday())
            after = first + timedelta(days = 7)
        elif self.period == "monthly":
            first = first.replace(day = 1)
            after = (first + timedelta(days = 31)).replace(day = 1)
        else:
            after = first + timedelta(days = 1)

        def midnight(day: date) -> datetime:
            # Where the clock skips midnight, fold 0 reads as the instant it jumps.
            return datetime.combine(day, wall_time.min, tzinfo = zone)

        return midnight(first), midnight(after)

    def loosened_by(self, new: "Plan") -> bool:
        """Lowering an amount is the only change that can never let more tokens through."""
        if not self.active:
            return False
        caps, new_caps = self.caps(), new.caps()
        if not new.active or caps.keys() != new_caps.keys():
            return True
        if (self.period, self.zone, self.counting) != (new.period, new.zone, new.counting):
            return True
        return any(
            cap is not None and (new_caps[scope] is None or new_caps[scope] > cap)
            for scope, cap in caps.items()
        )


@dataclass(frozen = True)
class Meter:
    scope: str
    used: int
    cap: Optional[int]

    @property
    def reached(self) -> bool:
        return self.cap is not None and self.used >= self.cap


@dataclass(frozen = True)
class Standing:
    plan: Plan
    starts_at: datetime
    resets_at: datetime
    meters: tuple[Meter, ...]
    extra: str  # "available", "ready" (allowed, not sent yet) or "used"
    has_password: bool

    def blocked(self, source: Optional[str] = None) -> Optional[Meter]:
        if not self.plan.active:
            return None
        scopes = (source, EVERYTHING) if source else (LOCAL, CLOUD, EVERYTHING)
        return next((m for m in self.meters if m.reached and m.scope in scopes), None)


_SCOPE_TEXT = {EVERYTHING: "", LOCAL: " for models on this computer", CLOUD: " for cloud models"}
_PERIOD_TEXT = {"daily": "today", "weekly": "this week", "monthly": "this month"}


class TokenLimitReached(HTTPException, RuntimeError):
    """A 429 to a caller still waiting; a tool loop that already did some work ends with ``event`` instead."""

    def __init__(self, standing: Standing, meter: Meter) -> None:
        resets = standing.resets_at
        self.resets = (
            f"New calls can start again on {resets:%a %d %b %Y at %H:%M} ({standing.plan.zone})."
        )
        self.message = (
            f"Token limit{_SCOPE_TEXT[meter.scope]} reached: {meter.used:,} of {meter.cap:,} "
            f"tokens used {_PERIOD_TEXT[standing.plan.period]}. {self.resets}"
        )
        super().__init__(
            status_code = 429,
            detail = {"message": self.message, "code": REACHED},
            headers = {
                "Retry-After": str(max(1, math.ceil(resets.timestamp() - time.time()))),
                # Read by the OpenAI and Anthropic clients: waiting a few seconds cannot help.
                "x-should-retry": "false",
            },
        )

    def __str__(self) -> str:
        return self.message

    def event(self) -> dict[str, str]:
        """Studio's chat shows its own notice; everyone else gets this text after the reply so far."""
        return {
            "type": "token_limit",
            "text": f"\n\nStopped because the token limit was reached. {self.resets}",
        }


def _standing(conn: sqlite3.Connection, now: float) -> Standing:
    row = db.read(conn)
    plan = (
        Plan()
        if row is None
        else Plan(
            active = bool(row["active"]),
            period = row["period"],
            zone = row["zone"],
            counting = row["counting"],
            separate = bool(row["separate"]),
            total_cap = row["total_cap"],
            local_cap = row["local_cap"],
            cloud_cap = row["cloud_cap"],
        )
    )
    starts_at, resets_at = plan.window(now)
    input_column = "new_input" if plan.counting == "new" else "input"
    used = {
        source: use[input_column] + use["output"]
        for source, use in db.use_between(
            conn, starts_at.timestamp(), resets_at.timestamp()
        ).items()
    }
    extra = "available"
    if row is not None and row["extra_at"] and row["extra_at"] >= starts_at.timestamp():
        taken = row["extra_spent"] or _extra_in_flight[row["extra_reply"]] > 0
        extra = "used" if taken else "ready"
    return Standing(
        plan = plan,
        starts_at = starts_at,
        resets_at = resets_at,
        meters = tuple(
            Meter(scope, sum(used.values()) if scope == EVERYTHING else used.get(scope, 0), cap)
            for scope, cap in plan.caps().items()
        ),
        extra = extra,
        has_password = row is not None and row["lock_hash"] is not None,
    )


def _runs_on_extra(conn: sqlite3.Connection, standing: Standing, reply: Optional[_Reply]) -> bool:
    if reply is None or standing.extra == "available":
        return False
    row = db.read(conn)
    if standing.extra == "ready":
        # Not for a reply that was already running in another chat when it was allowed.
        return reply.began >= row["extra_at"]
    return row["extra_reply"] == reply.id


def _refuse_if_reached(
    conn: sqlite3.Connection, source: Optional[str], reply: Optional[_Reply], now: float
) -> tuple[Standing, bool]:
    standing = _standing(conn, now)
    meter = standing.blocked(source)
    if meter is None:
        return standing, False
    if not _runs_on_extra(conn, standing, reply):
        raise TokenLimitReached(standing, meter)
    return standing, True


def _check(source: Optional[str], reply: Optional[_Reply]) -> None:
    with connection() as conn:
        _refuse_if_reached(conn, source, reply, time.time())


def _unlock(conn: sqlite3.Connection, password: Optional[str]) -> None:
    row = db.read(conn)
    if row is None or row["lock_hash"] is None:
        return
    if not password or not verify_password(password, row["lock_salt"], row["lock_hash"]):
        raise WrongPassword


def standing() -> Standing:
    with connection() as conn:
        return _standing(conn, time.time())


def change_plan(changes: dict[str, Any], password: Optional[str] = None) -> Standing:
    with connection("BEGIN IMMEDIATE") as conn:
        current = _standing(conn, time.time()).plan
        plan = replace(current, **changes)
        resolve_timezone(plan.zone)
        if plan.active and not any(plan.caps().values()):
            raise ValueError("Enter how many tokens to allow.")
        if password or current.loosened_by(plan):
            _unlock(conn, password)
        db.write(conn, **vars(plan))
        after = _standing(conn, time.time())
    _off_until.pop(studio_db_path(), None)
    return after


def set_password(new: Optional[str], current: Optional[str] = None) -> Standing:
    with connection("BEGIN IMMEDIATE") as conn:
        _unlock(conn, current)
        salt, hashed = hash_password(new) if new else (None, None)
        db.write(conn, lock_salt = salt, lock_hash = hashed)
        return _standing(conn, time.time())


def allow_extra_reply(password: Optional[str] = None) -> Standing:
    """Once per period; asking again before it is sent changes nothing."""
    with connection("BEGIN IMMEDIATE") as conn:
        _unlock(conn, password)
        before = _standing(conn, time.time())
        if before.extra == "ready":
            return before
        if before.extra == "used" or before.blocked() is None:
            raise ExtraReplyUnavailable
        db.write(conn, extra_at = time.time(), extra_reply = None, extra_spent = False)
        return replace(before, extra = "ready")


def on_ledger(action: Callable[..., Any], *args: Any) -> "asyncio.Future[Any]":
    return asyncio.wrap_future(_ledger.submit(run_as, current_account(), action, *args))


@dataclass(frozen = True)
class _Charge:
    account: Any
    slot: int
    source: str
    input: int
    new_input: int
    extra_reply: Optional[str]


def _open_charge(
    source: str, input: int, new_input: int, reply: Optional[_Reply]
) -> Optional[_Charge]:
    now = time.time()
    with connection("BEGIN IMMEDIATE") as conn:
        standing, extra = _refuse_if_reached(conn, source, reply, now)
        if not standing.plan.active:
            _limited.discard(studio_db_path())
            return None
        slot = int(now // db.SLOT_SECONDS)
        # Charged before it runs, so calls started together see each other.
        db.add_use(conn, slot, source, input, new_input, 0)
        if extra:
            db.write(conn, extra_reply = reply.id)
    if extra:
        _extra_in_flight[reply.id] += 1
    return _Charge(current_account(), slot, source, input, new_input, reply.id if extra else None)


def _close_charge(charge: _Charge, input: int, new_input: int, output: int) -> None:
    reply = charge.extra_reply
    if reply is not None:
        _extra_in_flight.subtract((reply,))
    with connection("BEGIN IMMEDIATE") as conn:
        db.add_use(
            conn,
            charge.slot,
            charge.source,
            input - charge.input,
            new_input - charge.new_input,
            output,
        )
        if reply is not None and output and db.read(conn)["extra_reply"] == reply:
            db.write(conn, extra_spent = True)


def _log_failure(future) -> None:
    if not future.cancelled() and (exc := future.exception()) is not None:
        logger.warning("usage_cap.charge_failed", error = str(exc))


def _text_tokens(text: str) -> int:
    ascii_chars = len(text.encode("ascii", "ignore"))
    return len(text) - ascii_chars + ascii_chars // 4


def _rough_tokens(value: Any) -> int:
    if isinstance(value, str):
        start = value[:_LONGEST_PLAIN_RUN]
        base64 = len(value) > len(start) and start.isascii() and len(start.split(None, 1)) == 1
        return _MEDIA_TOKENS if base64 or value.startswith("data:") else _text_tokens(value)
    if isinstance(value, dict):
        return sum(map(_rough_tokens, value.values()))
    if isinstance(value, (list, tuple)):
        if value and type(value[0]) is int:
            return len(value)
        return sum(_MESSAGE_TOKENS + _rough_tokens(item) for item in value)
    return 0


def _estimate_input(payload: dict[str, Any]) -> tuple[int, float]:
    """Input tokens, and the share after the last assistant turn: all before it was sent or written earlier."""
    parts = [payload.get(key) for key in ("messages", "system", "tools", "prompt")]
    whole = max(1, sum(map(_rough_tokens, parts)))
    if _input_is_old.get():
        return whole, 0.0
    turns = payload.get("messages") or []
    answered = [
        index
        for index, turn in enumerate(turns)
        if isinstance(turn, dict) and turn.get("role") == "assistant"
    ]
    share = _rough_tokens(turns[answered[-1] + 1 :]) / whole if answered else 1.0
    return whole, min(1.0, share)


def _count(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


class ModelCall:
    """Enter it (``with`` or ``async with``) to be admitted; leaving it charges what the call used."""

    def __init__(self, source: str, payload: dict[str, Any]) -> None:
        self._source = source
        self._payload = payload
        self._charge: Optional[_Charge] = None
        self._share = 1.0
        self._input = self._output = 0
        self._heard = self._heard_wide = 0
        self._failed = self._followed = False
        self._line = b""

    def _submit(self):
        if _is_off():
            return None
        input, self._share = _estimate_input(self._payload)
        self._payload = {}
        return _ledger.submit(
            run_as,
            current_account(),
            _open_charge,
            self._source,
            input,
            round(input * self._share),
            _reply.get(),
        )

    def __enter__(self) -> "ModelCall":
        opening = self._submit()
        self._charge = opening and opening.result()
        return self

    async def __aenter__(self) -> "ModelCall":
        if opening := self._submit():
            try:
                self._charge = await asyncio.wrap_future(opening)
            except asyncio.CancelledError:
                opening.add_done_callback(self._abandon)
                raise
        return self

    def _abandon(self, opening) -> None:
        if not opening.cancelled() and opening.exception() is None:
            self._charge = opening.result()
            self.settle(failed = True)

    def __exit__(self, kind, exc, traceback) -> None:
        if not self._followed:
            failed = kind is not None and issubclass(kind, Exception)
            self.settle(failed = failed and not issubclass(kind, TokenLimitReached))

    async def __aexit__(self, *exc_info) -> None:
        self.__exit__(*exc_info)

    def hear(self, text: Any) -> None:
        """Written text, counted only if the engine never reports how much it wrote."""
        if self._charge is not None and isinstance(text, str):
            plain = len(text.encode("ascii", "ignore"))
            self._heard += plain
            self._heard_wide += len(text) - plain

    def read(self, event: Any) -> None:
        if self._charge is None or not isinstance(event, dict):
            return
        if event.get("error"):
            self._failed = True
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        timings = event.get("timings") if isinstance(event.get("timings"), dict) else {}
        input = _count(usage.get("prompt_tokens")) or _count(usage.get("input_tokens"))
        output = _count(usage.get("completion_tokens")) or _count(usage.get("output_tokens"))
        # Some providers leave thinking out of the completion but not out of the total.
        output = max(output, _count(usage.get("total_tokens")) - input if input else 0)
        self._input = (
            input
            or _count(timings.get("prompt_n")) + _count(timings.get("cache_n"))
            # llama-server names the prompt's size while still reading it.
            or _count((event.get("prompt_progress") or {}).get("total"))
            or self._input
        )
        self._output = max(self._output, output, _count(timings.get("predicted_n")))
        choices = event.get("choices")
        for choice in choices if isinstance(choices, list) else ():
            if not isinstance(choice, dict):
                continue
            self.hear(choice.get("text"))
            said = choice.get("delta") or choice.get("message")
            if isinstance(said, dict):
                self.hear(said.get("content"))
                self.hear(said.get("reasoning_content") or said.get("reasoning"))
                for tool in said.get("tool_calls") or ():
                    self.hear(((tool or {}).get("function") or {}).get("arguments"))

    def read_worker(self, stats: Any, replies: Iterable[str]) -> None:
        for report in stats if isinstance(stats, list) else [stats]:
            usage = (report or {}).get("usage") or {}
            self._input += _count(usage.get("prompt_tokens"))
            self._output += _count(usage.get("completion_tokens"))
        for reply in replies:
            self.hear(reply)

    def read_line(self, line: str | bytes) -> None:
        if self._charge is None:
            return
        text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
        try:
            self.read(json.loads(text.removeprefix("data:")))
        except ValueError:
            pass  # A comment, an event name or [DONE].

    def read_response(self, response: httpx.Response) -> httpx.Response:
        if self._charge is not None:
            if response.status_code == 200:
                self.read(response.json())
            else:
                self._failed = True
        return response

    def follow(self, response: Optional[httpx.Response]) -> Optional[httpx.Response]:
        """Reads the stream as its caller does, and settles when that closes."""
        if response is not None and self._charge is not None:
            if response.status_code == 200:
                self._followed = True
                response.stream = _FollowedStream(response.stream, self)
            else:
                self._failed = True
        return response

    def read_bytes(self, chunk: bytes) -> None:
        *lines, self._line = (self._line + chunk).split(b"\n")
        for line in lines:
            self.read_line(line.strip())

    def settle(self, *, failed: bool = False) -> None:
        charge, self._charge = self._charge, None
        if charge is None:
            return
        output = self._output or self._heard_wide + self._heard // 4
        input = self._input or charge.input
        if output == 0 and (failed or self._failed):
            input = 0
        _ledger.submit(
            run_as,
            charge.account,
            _close_charge,
            charge,
            input,
            round(input * self._share),
            output,
        ).add_done_callback(_log_failure)


class _FollowedStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, stream: Any, call: ModelCall) -> None:
        self._stream = stream
        self._call = call

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._stream:
            self._call.read_bytes(chunk)
            yield chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._stream:
            self._call.read_bytes(chunk)
            yield chunk

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            self._call.settle()

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._call.settle()


def _is_off() -> bool:
    path = studio_db_path()
    if path in _limited:
        return False
    if monotonic() < _off_until.get(path, 0.0):
        return True
    try:
        with connection() as conn:
            row = db.read(conn)
    except sqlite3.Error as exc:
        # A limit nobody set must not stop a chat; one already seen is in _limited.
        logger.warning("usage_cap.unreadable", error = str(exc))
        return True
    if row is not None and row["active"]:
        _limited.add(path)
        return False
    _off_until[path] = monotonic() + _OFF_FOR_SECONDS
    return True


def check(source: Optional[str] = None) -> None:
    if not _is_off():
        _ledger.submit(run_as, current_account(), _check, source, _reply.get()).result()


def refusal(source: Optional[str] = None) -> Optional[str]:
    """Why no call may start now, for work that goes on without the model or reports later."""
    try:
        check(source)
    except TokenLimitReached as exc:
        return str(exc)
    return None


def charge_finished(source: str, usage_line: Optional[str]) -> None:
    """For a call an agent made on its own between two of ours: its chat was already sent."""
    if usage_line and not _is_off():
        call = ModelCall(source, {})
        slot = int(time.time() // db.SLOT_SECONDS)
        call._charge, call._share = _Charge(current_account(), slot, source, 0, 0, None), 0.0
        call.read_line(usage_line)
        call.settle()


async def require(source: Optional[str] = None) -> None:
    """For a route: refuses while the request can still be answered with a plain 429."""
    if not _is_off():
        await on_ledger(_check, source, _reply.get())


def begin_reply(in_chat: bool) -> None:
    """Names the reply this request writes. Only a signed-in person's chat reply may be the extra one."""
    account = current_account()
    signed_in = account.credential_gen is not None and not account.via_api_key
    _reply.set(_Reply(uuid.uuid4().hex, time.time()) if in_chat and signed_in else None)


async def rereading_the_chat(work: Awaitable[Any]) -> Any:
    """For a call that only repackages the chat, such as a summary: none of its input is new."""
    token = _input_is_old.set(True)
    try:
        return await work
    finally:
        _input_is_old.reset(token)


def source_of(base_url: Optional[str], *, managed: bool = False) -> str:
    """A connection to a server on this machine runs on its hardware, not in the cloud."""
    host = urlsplit(base_url).hostname if base_url else None
    return LOCAL if managed or is_loopback_host(host) else CLOUD


def limit_as_text(events: Iterator[dict]) -> Iterator[dict]:
    """For a reader that knows only text: the stop reason as a segment of its own."""
    with closing(events):
        for event in events:
            if event.get("type") == "token_limit":
                yield {"type": "status", "text": ""}
                event = {**event, "type": "content"}
            yield event


async def metered_lines(
    source: str, payload: dict[str, Any], lines: AsyncIterator[str]
) -> AsyncIterator[str]:
    async with aclosing(lines), ModelCall(source, payload) as metered:
        async for line in lines:
            metered.read_line(line)
            yield line


def meters_chat_lines(source: Callable[[Any], Optional[str]]):
    """For a client method streaming event lines; ``source`` returns None where the call is metered elsewhere."""

    def decorate(method):
        @functools.wraps(method)
        def stream(self, *args, **kwargs):
            lines = method(self, *args, **kwargs)
            where = source(self)
            if where is None or _is_off():
                return lines
            payload = {"messages": args[0] if args else kwargs.get("messages")}
            return metered_lines(where, {**payload, "tools": kwargs.get("tools")}, lines)

        return stream

    return decorate


def meters_worker_reply(method, *, in_pieces: bool = False):
    """For a method yielding a local worker's reply so far, or its next piece with ``in_pieces``;
    its ``stats_holder`` ends with the usage."""

    @functools.wraps(method)
    def generate(self, *args, **kwargs):
        if _is_off():
            yield from method(self, *args, **kwargs)
            return
        if kwargs.get("stats_holder") is None:
            kwargs["stats_holder"] = {}
        payload = {
            "messages": kwargs.get("messages"),
            "system": kwargs.get("system_prompt"),
            "tools": kwargs.get("tools"),
            "prompt": kwargs.get("prompt_ids") or kwargs.get("rows"),
        }
        written: dict[int, str] = {}
        with ModelCall(LOCAL, payload) as metered, closing(method(self, *args, **kwargs)) as pieces:
            try:
                for piece in pieces:
                    row, text = piece if isinstance(piece, tuple) else (0, piece)
                    if hasattr(text, "openai_param"):  # a GenStreamError, also a str
                        metered.read({"error": str(text)})
                    elif isinstance(text, str):
                        written[row] = written.get(row, "") + text if in_pieces else text
                    yield piece
            finally:
                metered.read_worker(kwargs["stats_holder"].get("stats"), written.values())

    return generate
