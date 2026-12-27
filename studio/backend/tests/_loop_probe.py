# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading


class LoopProbe:
    """Slow work that ends once the event loop has run, so a paused machine cannot change the answer."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.loop_ran = threading.Event()
        self._results: list[bool] = []

    def block(self) -> None:
        """The slow work: only a blocked loop makes this wait time out."""
        self.entered.set()
        self._results.append(self.loop_ran.wait(20))

    async def tick(self) -> None:
        """Run as a task beside the code under test."""
        while not self.entered.is_set():
            await asyncio.sleep(0.01)
        self.loop_ran.set()

    @property
    def loop_stayed_free(self) -> bool:
        return bool(self._results) and all(self._results)
