# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""wait_tool_decision's park ceiling relies on this heartbeat tracking."""

from __future__ import annotations

import threading
import time
import uuid

# Three follower keep-alive periods; errs towards user present.
_ATTENDED_FOR_S = 45.0

_LOCK = threading.Lock()
_SEEN: dict[tuple[str, str], dict[str, float]] = {}


def _key(account_id: str, run_id: str) -> tuple[str, str]:
    # A missing account is its own scope, never a wildcard.
    return (account_id or "", run_id)


def new_follower_token() -> str:
    return uuid.uuid4().hex


def mark_subscriber_seen(
    run_id: str,
    follower: str,
    account_id: str = "",
) -> None:
    if not run_id or not follower:
        return
    with _LOCK:
        _SEEN.setdefault(_key(account_id, run_id), {})[follower] = time.monotonic()


def subscriber_departed(
    run_id: str,
    follower: str,
    account_id: str = "",
) -> None:
    if not run_id or not follower:
        return
    key = _key(account_id, run_id)
    with _LOCK:
        followers = _SEEN.get(key)
        if followers is None:
            return
        followers.pop(follower, None)
        if not followers:
            _SEEN.pop(key, None)


def is_attended(run_id: str, account_id: str = "") -> bool:
    if not run_id:
        return False
    key = _key(account_id, run_id)
    cutoff = time.monotonic() - _ATTENDED_FOR_S
    with _LOCK:
        followers = _SEEN.get(key)
        if not followers:
            return False
        for token, seen in list(followers.items()):
            if seen <= cutoff:
                del followers[token]
        if not followers:
            _SEEN.pop(key, None)
            return False
        return True


def attendance_for_tests(run_id: str, account_id: str = "") -> int:
    with _LOCK:
        return len(_SEEN.get(_key(account_id, run_id)) or {})


def reset_for_tests() -> None:
    with _LOCK:
        _SEEN.clear()
