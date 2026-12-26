# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-IP limit for the /p preview chat; in-process, so single-worker only."""

from __future__ import annotations

import threading
import time
from collections import deque

_WINDOW_SECONDS = 60.0
_MAX_REQUESTS = 20
_MAX_BUCKETS = 4096

_buckets: dict[str, deque] = {}
_lock = threading.Lock()


def _prune(bucket: deque, now: float) -> None:
    while bucket and now - bucket[0] > _WINDOW_SECONDS:
        bucket.popleft()


def _evict_aged(now: float) -> None:
    for key in list(_buckets.keys()):
        _prune(_buckets[key], now)
        if not _buckets[key]:
            del _buckets[key]


def check_rate_limit(key: str) -> int:
    now = time.monotonic()
    with _lock:
        bucket = _buckets.get(key)
        if bucket is None:
            if len(_buckets) >= _MAX_BUCKETS:
                _evict_aged(now)
            if len(_buckets) >= _MAX_BUCKETS:
                # Fail closed: evicting a live client resets its limit.
                return max(1, int(_WINDOW_SECONDS))
            bucket = _buckets[key] = deque()
        _prune(bucket, now)
        if len(bucket) >= _MAX_REQUESTS:
            return max(1, int(_WINDOW_SECONDS - (now - bucket[0])) + 1)
        bucket.append(now)
        return 0


def reset() -> None:
    with _lock:
        _buckets.clear()
