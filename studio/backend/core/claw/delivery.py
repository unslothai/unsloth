# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import shutil
import time
from datetime import datetime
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
SENT_KEEP_S = 30 * 24 * 3600
FINISHED_KEEP_S = 30 * 24 * 3600


class Delivery:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wakes: dict[str, asyncio.Event] = {}

    def wake(self, channel: Optional[str] = None) -> None:
        for name, event in self.wakes.items():
            if channel is None or name == channel:
                event.set()

    def targets(self, origins: Optional[Iterable[str]]) -> list[Channel]:
        wanted = None if origins is None else set(origins)
        return [
            channel
            for channel in self.claw.channels
            if channel.pushes and channel.bound() and (wanted is None or channel.name in wanted)
        ]

    def entries(self, out: Outgoing, origins: Optional[Iterable[str]]) -> list[dict]:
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
        kind: str = "info",
        action: Optional[str] = None,
        window_text: Optional[str] = None,
    ) -> None:
        for channel in self.claw.channels:
            if not channel.pushes:
                await channel.notice(
                    text if window_text is None else window_text, kind = kind, action = action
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
                await channel.notice(text)

    async def prune_loop(self) -> None:
        from core.claw import jobs
        while self.claw.running:
            await asyncio.to_thread(prune_sent_files)
            await asyncio.to_thread(prune_trash)
            await asyncio.to_thread(store.prune_inbound, store.now_ms() - FINISHED_KEEP_S * 1000)
            if await asyncio.to_thread(jobs.prune_finished):
                self.claw.emit("jobs_changed")
            await asyncio.sleep(3600)

    async def sender_loop(self, channel: Channel) -> None:
        wake = self.wakes.setdefault(channel.name, asyncio.Event())
        while self.claw.running:
            wake.clear()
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
                f"[Agent] {label} refused part of a {row['source']}: {'; '.join(refused)}",
                origins = (channel.name,),
            )
        return True


def _queue_all(rows: list[dict]) -> None:
    for row in rows:
        store.queue_outbox(row)


def prune_sent_files() -> None:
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


def prune_trash() -> None:
    root = claw_config.claw_home() / "jobs" / ".trash"
    if root.is_symlink() or not root.is_dir():
        return
    cutoff = time.time() - FINISHED_KEEP_S
    for folder in root.iterdir():
        try:
            # Moving a folder keeps its mtime: only the name says when it was thrown away.
            thrown = datetime.strptime(folder.name.rpartition("-")[2], "%Y%m%d%H%M%S").timestamp()
        except (ValueError, OverflowError, OSError):
            continue
        if thrown < cutoff:
            shutil.rmtree(folder, ignore_errors = True)
