# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What reaches the owner outside the conversation itself: system notices, and the durable outbox
each push channel sends from, oldest first and at least once."""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import store
from core.claw.channels.base import Channel, ChannelRefused, ChannelUnreachable, Outgoing
from core.claw.tools import SENT_DIR

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

OUTBOX_RETRY_S = 20.0
# Files send_file staged: kept this long so the window can still show them.
SENT_KEEP_S = 30 * 24 * 3600


class Delivery:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wakes: dict[str, asyncio.Event] = {}

    def wake(self, channel: Optional[str] = None) -> None:
        for name, event in self.wakes.items():
            if channel is None or name == channel:
                event.set()

    def targets(self, origins: Optional[Iterable[str]]) -> list[Channel]:
        """Bound push channels among these names (None: every bound one)."""
        wanted = None if origins is None else set(origins)
        return [
            channel
            for channel in self.claw.channels
            if channel.pushes and channel.bound() and (wanted is None or channel.name in wanted)
        ]

    def entries(self, out: Outgoing, origins: Optional[Iterable[str]]) -> list[dict]:
        """Outbox rows for `out`, one per bound push channel among `origins` that renders
        something."""
        rows = []
        for channel in self.targets(origins):
            steps = channel.render(out)
            if steps:
                rows.append(
                    {"channel": channel.name, "source": out.source, "steps": steps}
                    | channel.address()
                )
        return rows

    async def notify(
        self,
        text: str,
        *,
        origins: Optional[Iterable[str]] = None,
        durable: bool = False,
        markdown: bool = False,
        kind: str = "info",
        action: Optional[str] = None,
        window_text: Optional[str] = None,
    ) -> None:
        """A system notice, never presented as the assistant's reply. The window shows it (as
        `window_text` when given: the window offers buttons where Telegram names a command; an
        empty one when the window already shows the fact elsewhere);
        a push channel gets it when it is among `origins` (None: every bound one). A durable one
        (a failure the owner must hear about) goes through the outbox, so the outage that caused
        the failure cannot also lose the notice. So does any notice for a channel with messages
        still waiting there: it never overtakes the message it follows (the owner's own, quoted
        from another channel, or a text sent mid-turn)."""
        for channel in self.claw.channels:
            if not channel.pushes:
                await channel.notice(
                    text if window_text is None else window_text, markdown, kind, action
                )
        targets = self.targets(origins)
        queued = [
            channel
            for channel in targets
            if durable or await asyncio.to_thread(store.outbox_count, channel.name)
        ]
        rows = [
            {"channel": channel.name, "source": "notice", "steps": [{"plain": text}]}
            | channel.address()
            for channel in queued
        ]
        if rows:
            await asyncio.to_thread(_queue_all, rows)
            for row in rows:
                self.wake(row["channel"])
        for channel in targets:
            if channel not in queued:
                await channel.notice(text, markdown)

    async def sender_loop(self, channel: Channel) -> None:
        """Send this channel's queued messages oldest first. While the owner cannot be reached the
        rest wait, and sending is tried again every OUTBOX_RETRY_S or when something is queued."""
        wake = self.wakes.setdefault(channel.name, asyncio.Event())
        next_prune = 0.0
        while self.claw.running:
            wake.clear()
            if time.monotonic() >= next_prune:
                next_prune = time.monotonic() + 3600
                await asyncio.to_thread(prune_sent_files)
            waiting = False
            if channel.bound():
                for row in await asyncio.to_thread(store.pending_outbox, channel.name):
                    if not await self.deliver(channel, row):
                        waiting = True
                        break
            try:
                await asyncio.wait_for(wake.wait(), timeout = OUTBOX_RETRY_S if waiting else None)
            except asyncio.TimeoutError:
                pass

    async def deliver(self, channel: Channel, row: dict) -> bool:
        """Send one queued message from the step it reached; False when the owner cannot be
        reached. A step the platform refuses is reported to the owner and skipped."""
        if not channel.owns(row):
            # Written for an earlier pairing: never sent to whoever is paired now.
            logger.warning("claw: dropped a %s meant for an earlier pairing", row["source"])
            await asyncio.to_thread(store.outbox_done, row["id"])
            return True
        refused = []
        steps = row["steps"]
        for index in range(row["sent"], len(steps)):
            step = steps[index]
            try:
                await channel.send_step(row, step)
            except ChannelUnreachable as exc:
                logger.warning(
                    "claw: %s is unreachable, %s waits: %s", channel.name, row["source"], exc
                )
                return False
            except ChannelRefused as exc:
                refused.append(Path(step["file"]).name + f": {exc}" if "file" in step else str(exc))
            await asyncio.to_thread(store.outbox_progress, row["id"], steps, index + 1)
        await asyncio.to_thread(store.outbox_done, row["id"])
        if refused:
            self.claw.last_error = refused[-1]
            label = channel.name.capitalize()
            await self.notify(
                f"[claw] {label} refused part of a {row['source']}: {'; '.join(refused)}",
                origins = (channel.name,),
            )
        return True


def _queue_all(rows: list[dict]) -> None:
    for row in rows:
        store.queue_outbox(row)


def prune_sent_files() -> None:
    """Delete send_file copies past SENT_KEEP_S that no waiting message carries."""
    root = claw_config.claw_home() / SENT_DIR
    if not root.is_dir():
        return
    needed = {
        Path(step["file"]).parent.name
        for row in store.pending_outbox()
        for step in row["steps"]
        if "file" in step
    }
    cutoff = time.time() - SENT_KEEP_S
    for folder in root.iterdir():
        try:
            if folder.name not in needed and folder.lstat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors = True)
        except OSError:
            continue
