# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Collection, Optional

from utils.account_context import current_account_id

# Keyed by handle: a tool continuation can register before the previous leg unregisters.
_ACTIVE: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
# A generation registering late for a fenced account starts cancelled.
_FENCED: set[str] = set()
# (account, thread) -> what runs once the thread's last generation has left.
_AT_END: dict[tuple[str, Optional[str]], Callable[[list], None]] = {}


class ActiveGeneration:
    __slots__ = (
        "thread_id",
        "run_id",
        "cancel_event",
        "model",
        "kind",
        "account_id",
        "external",
        "_handle",
        "_borrowed",
    )

    def __init__(
        self,
        cancel_event: threading.Event,
        *,
        thread_id: Optional[str] = None,
        run_id: Optional[str] = None,
        model: Optional[str] = None,
        kind: str = "chat",
        account_id: Optional[str] = None,
        external: bool = False,
    ):
        self.account_id = account_id or current_account_id()
        self.external = external
        self.thread_id = thread_id or None
        self.run_id = run_id or None
        self.cancel_event = cancel_event
        self.model = model or None
        self.kind = kind
        self._handle: Optional[str] = None
        self._borrowed = False

    def __enter__(self) -> "ActiveGeneration":
        with _LOCK:
            # Borrow the supervisor's pre-load registration when event and run are reused.
            if self.run_id:
                for entry in _ACTIVE.values():
                    if (
                        entry["run_id"] != self.run_id
                        or entry["event"] is not self.cancel_event
                        or entry["account_id"] != self.account_id
                    ):
                        continue
                    if self.thread_id:
                        entry["thread_id"] = self.thread_id
                    if self.model:
                        entry["model"] = self.model
                    if self.kind:
                        entry["kind"] = self.kind
                    self._borrowed = True
                    return self
            self._handle = uuid.uuid4().hex
            _ACTIVE[self._handle] = {
                "handle": self._handle,
                "thread_id": self.thread_id,
                "run_id": self.run_id,
                "model": self.model,
                "kind": self.kind,
                "account_id": self.account_id,
                "external": self.external,
                "started_at": time.time(),
                "event": self.cancel_event,
            }
            if self.account_id in _FENCED:
                self.cancel_event.set()
        return self

    def __exit__(self, *exc) -> bool:
        if self._borrowed:
            self._borrowed = False
            return False
        handle, self._handle = self._handle, None
        if handle is not None:
            then = None
            with _LOCK:
                entry = _ACTIVE.pop(handle, None)
                if entry is not None and _AT_END:
                    key = entry["account_id"], entry["thread_id"]
                    if key[1] not in _running(key[0]):
                        then = _AT_END.pop(key, None)
            if then is not None:
                then([entry["thread_id"]])
        return False


def _running(account_id: str) -> set[Optional[str]]:
    """Call with _LOCK held."""
    return {e["thread_id"] for e in _ACTIVE.values() if e["account_id"] == account_id}


def when_idle(thread_ids: Collection[Optional[str]], then: Callable[[list], None]) -> None:
    """Calls ``then`` with the idle threads now, and with each other one when its last generation ends."""
    account_id = current_account_id()
    with _LOCK:
        running = _running(account_id)
        _AT_END.update({(account_id, id): then for id in thread_ids if id in running})
    then([id for id in thread_ids if id not in running])


def _matching(
    account_id: Optional[str],
    exclude: Collection[threading.Event],
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    return [
        e
        for e in _ACTIVE.values()
        if (account_id is None or e["account_id"] == account_id)
        and e["event"] not in exclude
        and (only is None or e["event"] in only)
        and (include_external or not e["external"])
    ]


def snapshot(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    """account_id=None is for shutdown or the arbiter."""
    with _LOCK:
        entries = _matching(account_id, exclude, only, include_external = include_external)
    entries.sort(key = lambda e: e["started_at"])
    return [
        {
            "handle": e["handle"],
            "thread_id": e["thread_id"],
            "run_id": e["run_id"],
            "model": e["model"],
            "kind": e["kind"],
            "account_id": e["account_id"],
            "started_at": e["started_at"],
        }
        for e in entries
    ]


def active_thread_ids(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[str]:
    seen: list[str] = []
    for e in snapshot(account_id, exclude, only, include_external = include_external):
        tid = e["thread_id"]
        if tid and tid not in seen:
            seen.append(tid)
    return seen


def count(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    *,
    include_external: bool = True,
) -> int:
    with _LOCK:
        if account_id is None and not exclude and include_external:
            return len(_ACTIVE)
        return len(_matching(account_id, exclude, include_external = include_external))


def external_durable_count() -> int:
    with _LOCK:
        return sum(
            1 for e in _ACTIVE.values() if e["external"] and getattr(e["event"], "durable", False)
        )


def foreign_count(account_id: str) -> int:
    with _LOCK:
        return sum(
            1 for e in _ACTIVE.values() if e["account_id"] != account_id and not e["external"]
        )


def cancel_all(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    *,
    include_external: bool = True,
) -> int:
    """Request callers must pass account_id; None cancels every account, for shutdown."""
    with _LOCK:
        events = [
            e["event"] for e in _matching(account_id, exclude, include_external = include_external)
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def cancel_thread(thread_id: str, account_id: Optional[str] = None) -> int:
    """thread ids are client-chosen, so cancellation is scoped by account."""
    if not thread_id:
        return 0
    scope = account_id or current_account_id()
    with _LOCK:
        events = [
            e["event"]
            for e in _ACTIVE.values()
            if e["thread_id"] == thread_id and e["account_id"] == scope
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def cancel_run(run_id: str, account_id: Optional[str] = None) -> int:
    if not run_id:
        return 0
    scope = account_id or current_account_id()
    with _LOCK:
        events = [
            e["event"]
            for e in _ACTIVE.values()
            if e["run_id"] == run_id and e["account_id"] == scope
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def fence(account_id: str) -> None:
    """Work registering after cancel_all is cancelled on entry."""
    with _LOCK:
        _FENCED.add(account_id)


def lift_fence(account_id: str) -> None:
    with _LOCK:
        _FENCED.discard(account_id)


def fenced(account_id: str) -> bool:
    with _LOCK:
        return account_id in _FENCED


def reset_for_tests() -> None:
    with _LOCK:
        _ACTIVE.clear()
        _FENCED.clear()
        _AT_END.clear()
