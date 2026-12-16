# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's activity events, as `GET /api/claw/events` streams them to `unsloth claw` and the
Claw window."""

from __future__ import annotations

import asyncio
import collections
import time
from typing import Any, Optional

from loggers import get_logger

from core.claw import store

logger = get_logger(__name__)


class ClawEvents:
    """A numbered event log with live subscribers. A subscriber is either a lease follower (the
    `unsloth claw` that started the claw; only these keep a CLI claw alive) or a viewer (a Studio
    tab; only used to know whether the owner is at the window)."""

    def __init__(self) -> None:
        self._events: collections.deque = collections.deque(maxlen = 500)
        self._seq = 0
        # queue -> the lease it follows, or None for a viewer
        self._subscribers: dict[asyncio.Queue, Optional[str]] = {}
        self._viewer_seen = 0.0
        self.follower_seen = 0.0

    def emit(
        self,
        kind: str,
        text: str = "",
        /,
        **extra: Any,
    ) -> dict:
        self._seq += 1
        event = {"seq": self._seq, "type": kind, "time": store.now_ms(), "text": text, **extra}
        self._events.append(event)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        if text:
            log = logger.warning if kind == "error" else logger.info
            log("claw %s: %s", kind, text[:300])
        return event

    def subscribe(self, lease_id: Optional[str] = None) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize = 1000)
        self._subscribers[queue] = lease_id
        self._touch(lease_id)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._touch(self._subscribers.pop(queue, None))

    def _touch(self, lease_id: Optional[str]) -> None:
        if lease_id is None:
            self._viewer_seen = time.monotonic()
        else:
            self.follower_seen = time.monotonic()

    def recent(self, after: int = 0) -> list[dict]:
        return [event for event in self._events if event["seq"] > after]

    @property
    def seq(self) -> int:
        return self._seq

    def following(self, lease_id: Optional[str]) -> bool:
        """Whether a subscriber follows `lease_id` now."""
        return lease_id is not None and lease_id in self._subscribers.values()

    def viewer_seen_within(self, seconds: float) -> bool:
        """Whether a Studio tab listens now or stopped listening less than `seconds` ago."""
        if any(lease is None for lease in self._subscribers.values()):
            return True
        return time.monotonic() - self._viewer_seen < seconds
