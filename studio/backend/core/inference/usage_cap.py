# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import math
import re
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

from core.scheduled_tasks.schedule import resolve_timezone
from loggers import get_logger
from storage import usage_cap_db as db
from storage.studio_db import on_wal_keeper_closed, usage_connection as connection, usage_home_key
from utils.account_context import current_account, current_account_id, run_as
from utils.hf_endpoint import is_loopback_host

logger = get_logger(__name__)

LOCAL, CLOUD, EVERYTHING = "local", "cloud", "all"
PERIODS = ("daily", "weekly", "monthly")
COUNTINGS = ("all", "new")
MAX_CAP = 10**15
REACHED = "token_limit_reached"
MIN_PASSWORD_CHARS = 4

_OFF_FOR_SECONDS = 5.0
_MEDIA_TOKENS = 1000
_MESSAGE_TOKENS = 4
_LONGEST_PLAIN_RUN = 4096

_ledger = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "usage-cap")
_off_until: dict[Any, float] = {}
_limited: set[Any] = set()
_last_local: dict[Any, _Charge] = {}
on_wal_keeper_closed(_last_local.clear)
on_wal_keeper_closed(_off_until.clear)
on_wal_keeper_closed(_limited.clear)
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
            return datetime.combine(day, wall_time.min, tzinfo = zone)

        return midnight(first), midnight(after)

    def loosened_by(self, new: "Plan") -> bool:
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
    extra: str
    has_password: bool

    def blocked(self, source: Optional[str] = None) -> Optional[Meter]:
        if not self.plan.active:
            return None
        scopes = (source, EVERYTHING) if source else (LOCAL, CLOUD, EVERYTHING)
        return next((m for m in self.meters if m.reached and m.scope in scopes), None)


_SCOPE_TEXT = {EVERYTHING: "", LOCAL: " for models on this computer", CLOUD: " for cloud models"}
_PERIOD_TEXT = {"daily": "today", "weekly": "this week", "monthly": "this month"}


class TokenLimitReached(HTTPException, RuntimeError):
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
                "x-should-retry": "false",
            },
        )

    def __str__(self) -> str:
        return self.message

    def event(self) -> dict[str, str]:
        return {
            "type": "token_limit",
            "text": f"\n\nStopped because the token limit was reached. {self.resets}",
        }

    def events(self, as_text: bool) -> Iterator[dict[str, str]]:
        event = self.event()
        if as_text:
            yield {"type": "status", "text": ""}
            event["type"] = "content"
        yield event


def _plan(row: Optional[sqlite3.Row]) -> Plan:
    if row is None:
        return Plan()
    return Plan(
        active = bool(row["active"]),
        period = row["period"],
        zone = row["zone"],
        counting = row["counting"],
        separate = bool(row["separate"]),
        total_cap = row["total_cap"],
        local_cap = row["local_cap"],
        cloud_cap = row["cloud_cap"],
    )


def _standing(conn: sqlite3.Connection, now: float) -> Standing:
    row = db.read(conn)
    plan = _plan(row)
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
    from auth.hashing import verify_password

    if not password or not verify_password(password, row["lock_salt"], row["lock_hash"]):
        raise WrongPassword


def standing() -> Standing:
    with connection() as conn:
        return _standing(conn, time.time())


def change_plan(changes: dict[str, Any], password: Optional[str] = None) -> Standing:
    with connection("BEGIN IMMEDIATE") as conn:
        current = _plan(db.read(conn))
        plan = replace(current, **changes)
        resolve_timezone(plan.zone)
        if plan.active and not any(plan.caps().values()):
            raise ValueError("Enter how many tokens to allow.")
        if password or current.loosened_by(plan):
            _unlock(conn, password)
        db.write(conn, **vars(plan))
        after = _standing(conn, time.time())
    key = _account_key()
    _last_local.pop(key, None)
    _off_until.pop(key, None)
    if plan.active:
        _limited.add(key)
    else:
        _limited.discard(key)
    return after


def set_password(new: Optional[str], current: Optional[str] = None) -> Standing:
    from auth.hashing import hash_password
    with connection("BEGIN IMMEDIATE") as conn:
        _unlock(conn, current)
        salt, hashed = hash_password(new) if new else (None, None)
        db.write(conn, lock_salt = salt, lock_hash = hashed)
        return _standing(conn, time.time())


def allow_extra_reply(password: Optional[str] = None) -> Standing:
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


@dataclass(slots = True)
class _Charge:
    account: Any
    slot: int
    source: str
    input: int
    new_input: int
    extra_reply: Optional[str]
    remaining: int = 0
    preflight_until: float = 0


def _open_charge(
    source: str, input: int, new_input: int, reply: Optional[_Reply]
) -> Optional[_Charge]:
    now = time.time()
    key = _account_key()
    _last_local.pop(key, None)
    with connection("BEGIN IMMEDIATE") as conn:
        standing, extra = _refuse_if_reached(conn, source, reply, now)
        if not standing.plan.active:
            _limited.discard(key)
            return None
        slot = int(now // db.SLOT_SECONDS)
        db.add_use(conn, slot, source, input, new_input, 0)
        if extra:
            db.write(conn, extra_reply = reply.id)
    if extra:
        _extra_in_flight[reply.id] += 1
    charge = _Charge(current_account(), slot, source, input, new_input, reply.id if extra else None)
    if source == LOCAL and not extra:
        for meter in standing.meters:
            if meter.scope in (LOCAL, EVERYTHING) and meter.cap is not None:
                charge.remaining = meter.cap - meter.used
                _last_local[key] = charge
    return charge


def _close_charge(charge: _Charge, input: int, new_input: int, output: int) -> None:
    key = _account_key()
    if _last_local.get(key) is not charge:
        _last_local.pop(key, None)
    reply = charge.extra_reply
    if reply is not None:
        _extra_in_flight[reply] -= 1
        if not _extra_in_flight[reply]:
            del _extra_in_flight[reply]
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
    if text.isascii():
        return len(text) // 4
    ascii_chars = len(text.encode("ascii", "ignore"))
    return len(text) - ascii_chars + ascii_chars // 4


def _rough_tokens(value: Any) -> int:
    if isinstance(value, str):
        start = value[:_LONGEST_PLAIN_RUN]
        base64 = len(value) > len(start) and re.fullmatch(r"[a-zA-Z0-9+/=_-]+", start)
        return _MEDIA_TOKENS if base64 or value.startswith("data:") else _text_tokens(value)
    if isinstance(value, dict):
        return sum(map(_rough_tokens, value.values()))
    if isinstance(value, (list, tuple)):
        if value and type(value[0]) is int:
            return len(value)
        if value and isinstance(value[0], bytes):
            return len(value) * _MEDIA_TOKENS
        return sum(_MESSAGE_TOKENS + _rough_tokens(item) for item in value)
    return 0


def _estimate_input(payload: dict[str, Any]) -> tuple[int, float]:
    parts = [payload.get(key) for key in ("messages", "system", "tools", "prompt")]
    whole = max(1, sum(map(_rough_tokens, parts)))
    if _input_is_old.get():
        return whole, 0.0
    turns = payload.get("messages") or []
    if isinstance(turns, (list, tuple)):
        for index in range(len(turns) - 1, -1, -1):
            turn = turns[index]
            if isinstance(turn, dict) and turn.get("role") == "assistant":
                return whole, min(1.0, _rough_tokens(turns[index + 1 :]) / whole)
    return whole, 1.0


def _count(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


class ModelCall:
    def __init__(self, source: str, payload: dict[str, Any]) -> None:
        self._source = source
        self._payload = payload
        self._charge: Optional[_Charge] = None
        self._share = 1.0
        self._input = self._output = self._total = 0
        self._heard = self._heard_wide = 0
        self._failed = self._followed = False
        self._line = b""

    def _submit(self):
        if not enabled():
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
        if self._charge is not None and isinstance(text, str):
            plain = len(text) if text.isascii() else len(text.encode("ascii", "ignore"))
            self._heard += plain
            self._heard_wide += len(text) - plain

    def read(self, event: Any) -> None:
        if self._charge is None or not isinstance(event, dict):
            return
        if event.get("error"):
            self._failed = True
        if isinstance(progress := event.get("prompt_progress"), dict):
            self._input = _count(progress.get("total")) or self._input
        if isinstance(timings := event.get("timings"), dict):
            prompt = _count(timings.get("prompt_n")) + _count(timings.get("cache_n"))
            self._input = prompt or self._input
            self._output = max(self._output, _count(timings.get("predicted_n")))
        if isinstance(usage := event.get("usage"), dict):
            prompt = _count(usage.get("prompt_tokens")) or (
                _count(usage.get("input_tokens"))
                + _count(usage.get("cache_read_input_tokens"))
                + _count(usage.get("cache_creation_input_tokens"))
            )
            output = _count(usage.get("completion_tokens")) or _count(usage.get("output_tokens"))
            self._input = prompt or self._input
            self._output = max(self._output, output)
            self._total = max(self._total, _count(usage.get("total_tokens")))
        choices = event.get("choices")
        for choice in choices if isinstance(choices, list) else ():
            if not isinstance(choice, dict):
                continue
            self.hear(choice.get("text"))
            said = choice.get("delta") or choice.get("message")
            if isinstance(said, dict):
                content = said.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            self.hear(part.get("text") or part.get("thinking"))
                else:
                    self.hear(content)
                if said.get("refusal"):
                    self.hear(said["refusal"])
                if said.get("reasoning_details"):
                    from core.inference.sse_control_frames import delta_reasoning_text
                    self.hear(delta_reasoning_text(said) or said.get("reasoning"))
                else:
                    self.hear(said.get("reasoning_content") or said.get("reasoning"))
                tools = said.get("tool_calls")
                for tool in tools if isinstance(tools, list) else ():
                    fn = tool.get("function") if isinstance(tool, dict) else None
                    if isinstance(fn, dict):
                        self.hear(fn.get("arguments"))
                if isinstance(fn := said.get("function_call"), dict):
                    self.hear(fn.get("arguments"))

    def read_worker(self, stats: Any, replies: Iterable[str]) -> None:
        for report in stats if isinstance(stats, list) else [stats]:
            usage = (report or {}).get("usage") or {}
            self._input += _count(usage.get("prompt_tokens"))
            self._output += _count(usage.get("completion_tokens"))
        for reply in replies:
            self.hear(reply)

    def read_line(self, line: str | bytes) -> None:
        if not line or self._charge is None:
            return
        text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
        data = text.removeprefix("data:").lstrip()
        if not data.startswith("{"):
            return
        try:
            self.read(json.loads(data))
        except ValueError:
            pass

    def read_response(self, response: httpx.Response) -> httpx.Response:
        if self._charge is not None:
            if response.status_code == 200:
                self.read(response.json())
            else:
                self._failed = True
        return response

    def follow(self, response: Optional[httpx.Response]) -> Optional[httpx.Response]:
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
        if self._line:
            self.read_line(self._line.strip())
            self._line = b""
        charge, self._charge = self._charge, None
        if charge is None:
            return
        output = self._output or self._heard_wide + (self._heard + 3) // 4
        input = self._input or charge.input
        if self._total:
            if self._input:
                output = max(self._output, self._total - self._input)
            output = min(output, self._total)
            input = self._total - output
        if output == 0 and (failed or self._failed):
            input = 0
        key = usage_home_key(), charge.account.account_id
        if _last_local.get(key) is not charge:
            _last_local.pop(key, None)
        elif charge.remaining > input + output:
            charge.preflight_until = monotonic() + 1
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


def _account_key():
    return usage_home_key(), current_account_id()


def enabled() -> bool:
    path = _account_key()
    if path in _limited:
        return True
    if monotonic() < _off_until.get(path, 0.0):
        return False
    try:
        with connection() as conn:
            row = db.read(conn)
    except sqlite3.Error as exc:
        logger.warning("usage_cap.unreadable", error = str(exc))
        return False
    if row is not None and row["active"]:
        _limited.add(path)
        return True
    _off_until[path] = monotonic() + _OFF_FOR_SECONDS
    return False


def check(source: Optional[str] = None) -> None:
    if enabled():
        _ledger.submit(run_as, current_account(), _check, source, _reply.get()).result()


def refusal(source: Optional[str] = None) -> Optional[str]:
    try:
        check(source)
    except TokenLimitReached as exc:
        return str(exc)
    return None


def charge_finished(source: str, usage_line: Optional[str]) -> None:
    if usage_line and enabled():
        call = ModelCall(source, {})
        slot = int(time.time() // db.SLOT_SECONDS)
        call._charge, call._share = _Charge(current_account(), slot, source, 0, 0, None), 0.0
        call.read_line(usage_line)
        call.settle()


async def require(source: Optional[str] = None) -> None:
    if enabled():
        # Dispatch always rechecks inside BEGIN IMMEDIATE.
        if source == LOCAL and (last := _last_local.pop(_account_key(), None)):
            if last.preflight_until > monotonic():
                return
        await on_ledger(_check, source, _reply.get())


def begin_reply(in_chat: bool) -> None:
    account = current_account()
    if in_chat and account.credential_gen is not None and not account.via_api_key and enabled():
        _reply.set(_Reply(uuid.uuid4().hex, time.time()))
    elif _reply.get() is not None:
        _reply.set(None)


async def rereading_the_chat(work: Awaitable[Any]) -> Any:
    token = _input_is_old.set(True)
    try:
        return await work
    finally:
        _input_is_old.reset(token)


def source_of(base_url: Optional[str], *, managed: bool = False) -> str:
    host = urlsplit(base_url).hostname if base_url else None
    return LOCAL if managed or is_loopback_host(host) else CLOUD


async def metered_lines(
    source: str, payload: dict[str, Any], lines: AsyncIterator[str]
) -> AsyncIterator[str]:
    async with aclosing(lines), ModelCall(source, payload) as metered:
        async for line in lines:
            metered.read_line(line)
            yield line


def meters_chat_lines(source: str | Callable[[Any, dict], Optional[str]]):
    def decorate(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        def stream(self, *args, **kwargs):
            lines = method(self, *args, **kwargs)
            if not enabled():
                return lines
            params = signature.bind(self, *args, **kwargs).arguments if args else kwargs
            where = source(self, params) if callable(source) else source
            return lines if where is None else metered_lines(where, params, lines)

        return stream

    return decorate


def meters_worker_reply(method, *, in_pieces: bool = False):
    @functools.wraps(method)
    def generate(self, *args, **kwargs):
        return (tracked if enabled() else method)(self, *args, **kwargs)

    def tracked(self, *args, **kwargs):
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
                    if hasattr(text, "openai_param"):
                        metered.read({"error": str(text)})
                    elif isinstance(text, str):
                        if in_pieces:
                            metered.hear(text)
                        else:
                            written[row] = text
                    yield piece
            finally:
                metered.read_worker(kwargs["stats_holder"].get("stats"), written.values())

    return generate
