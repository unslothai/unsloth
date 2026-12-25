# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-chat computer use state. Memory only, so a restart asks again."""

from __future__ import annotations

import contextlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

GRANT_IDLE_S = 30 * 60.0
_CONTROL_HOLD_S = 20.0
_CONTROL_WAIT_S = 30.0
_MAX_SESSIONS = 64

COORDINATES = ("pixels", "grid")

Key = tuple[str, str]


@dataclass
class Session:
    granted: bool = False
    apps: set = field(default_factory = set)
    used: float = 0.0
    coordinates: str = "pixels"
    budget: Any = None
    frame: Any = None
    display: Optional[int] = None
    # Where the last action left the pointer, to tell the user's own move to a corner from ours.
    pointer: Optional[tuple[float, float]] = None
    # Where the user had left it when the chat began, until it is seen elsewhere.
    begun: bool = False
    rest: Optional[tuple[float, float]] = None
    # "pointer" or "switch". Only the user lifts it, so a chat with Full access can't carry on.
    stopped: str = ""
    # Clicks in a row near one spot that changed nothing: (how many, x, y in the picture).
    misses: tuple = (0, 0.0, 0.0)
    # Controls listed with the latest screenshot. A number is only good for that list.
    controls: list = field(default_factory = list)
    # Last decision-model answers, keyed by the step and the controls that were listed.
    picks: dict = field(default_factory = dict)


_lock = threading.RLock()
_sessions: "OrderedDict[Key, Session]" = OrderedDict()
_control = threading.Lock()
_holder: Optional[Key] = None
_held_at = 0.0
_halts: dict[str, int] = {}
# Where any chat's last action left the pointer: a corner another chat clicked is not the user's stop.
placed: Optional[tuple[float, float]] = None
# The corner that last stopped a chat, until the pointer leaves it: no other chat may call it resting.
stop_corner: Optional[tuple[float, float]] = None


def session_key(session_id: Optional[str]) -> Key:
    from utils.account_context import current_account_id
    return (current_account_id() or "", session_id or "")


def session(key: Key) -> Session:
    with _lock:
        found = _sessions.get(key)
        if found is None:
            found = _sessions[key] = Session()
            # A stop outlives eviction: forgetting it would let a Full access chat carry on.
            idle = [k for k, s in _sessions.items() if not s.stopped and k != key]
            for old in idle[: max(0, len(_sessions) - _MAX_SESSIONS)]:
                del _sessions[old]
        else:
            _sessions.move_to_end(key)
        return found


def is_granted(key: Key) -> bool:
    with _lock:
        found = _sessions.get(key)
        if found is None or not found.granted:
            return False
        if time.monotonic() - found.used > GRANT_IDLE_S:
            found.granted = False
            found.apps.clear()
            return False
        return True


def grant(key: Key) -> None:
    with _lock:
        found = session(key)
        found.granted = True
        found.used = time.monotonic()


def touch(key: Key) -> None:
    with _lock:
        session(key).used = time.monotonic()


def revoke(key: Key) -> None:
    with _lock:
        found = _sessions.get(key)
        if found is not None:
            found.granted = False
            found.apps.clear()
            found.frame = None


def stop(key: Key) -> None:
    with _lock:
        revoke(key)
        session(key).stopped = "pointer"


def is_stopped(key: Key) -> bool:
    with _lock:
        found = _sessions.get(key)
        return found is not None and bool(found.stopped)


def resume(key: Key) -> None:
    with _lock:
        found = _sessions.get(key)
        if found is not None:
            found.stopped = ""


def stopped_count(account_id: str) -> int:
    with _lock:
        return sum(
            1
            for (account, _session), found in _sessions.items()
            if account == (account_id or "") and found.stopped == "pointer"
        )


def resume_account(account_id: str) -> int:
    """Stopped chats may use the computer again; their go-ahead stays withdrawn."""
    with _lock:
        count = 0
        for (account, _session), found in _sessions.items():
            if account == (account_id or "") and found.stopped:
                found.stopped = ""
                count += 1
        return count


def halts(account_id: str) -> int:
    return _halts.get(account_id or "", 0)


def halt_running(account_id: str) -> None:
    with _lock:
        _halts[account_id or ""] = halts(account_id) + 1


def revoke_account(account_id: str) -> int:
    """Every chat of this account asks again and stays stopped: a running turn keeps its tool."""
    halt_running(account_id)
    with _lock:
        count = 0
        for (account, _session), found in _sessions.items():
            if account != (account_id or ""):
                continue
            found.stopped = found.stopped or "switch"
            if found.granted:
                found.granted = False
                found.apps.clear()
                found.frame = None
                count += 1
        return count


def set_coordinates(
    key: Key,
    mode: str,
    budget: Any = None,
) -> None:
    with _lock:
        found = session(key)
        found.coordinates = mode if mode in COORDINATES else "pixels"
        found.budget = budget


class ControlBusy(RuntimeError):
    pass


@contextlib.contextmanager
def control(
    key: Key,
    cancel_event = None,
    *,
    take_over: bool = False,
) -> Iterator[None]:
    """One chat acts at a time. `take_over`: the user just allowed this chat's call."""
    global _holder, _held_at
    deadline = time.monotonic() + _CONTROL_WAIT_S
    while not _control.acquire(timeout = 0.25):
        if cancel_event is not None and cancel_event.is_set():
            raise ControlBusy("the computer action was stopped.")
        if time.monotonic() > deadline:
            raise ControlBusy("another chat is using the computer; try again when it is done.")
    try:
        with _lock:
            now = time.monotonic()
            if not take_over and _holder not in (None, key) and now - _held_at < _CONTROL_HOLD_S:
                raise ControlBusy("another chat is using the computer; try again when it is done.")
            _holder, _held_at = key, now
        try:
            yield
        finally:
            with _lock:
                _held_at = time.monotonic()
    finally:
        _control.release()


def place(key: Key, x: float, y: float) -> None:
    global placed
    with _lock:
        session(key).pointer = placed = (x, y)


def reset() -> None:
    global _holder, _held_at, placed, stop_corner
    with _lock:
        _sessions.clear()
        _halts.clear()
        _holder, _held_at, placed, stop_corner = None, 0.0, None, None
