# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Studio channel: the Claw window. It pushes nothing: the conversation thread is the window's
record, and replies, interim texts and deliveries are written there whatever the channel. Notices
and approval prompts reach the window as events."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any, Optional

from core.claw import store
from core.claw.channels.base import Channel

if TYPE_CHECKING:
    from core.claw.approvals import ApprovalRequest
    from core.claw.service import ClawService

NOTICES_KEY = "studio_notices"
NOTICES_KEEP = 50


class StudioChannel(Channel):
    name = "studio"
    pushes = False

    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw

    def bound(self) -> bool:
        return self.claw.running

    async def notice(
        self,
        text: str,
        markdown: bool = False,
        kind: str = "info",
        action: Optional[str] = None,
    ) -> None:
        text = text.removeprefix("[claw] ").strip()
        if not text:
            return
        entry = {
            "id": uuid.uuid4().hex,
            "at": store.now_ms(),
            "text": text,
            "markdown": markdown,
            "kind": kind,
            # "retry": the window offers Retry, as Telegram users send /retry.
            **({"action": action} if action else {}),
        }
        await asyncio.to_thread(_keep_notice, entry)
        self.claw.emit("studio_notice", notice = entry)

    async def clear(self, kind: str) -> None:
        """Drop the notices of `kind` that are no longer true (a new turn, the model back)."""
        removed = await asyncio.to_thread(_drop_kind, kind)
        if removed:
            self.claw.emit("studio_notices_cleared", ids = removed)

    async def ask_approval(self, request: "ApprovalRequest") -> None:
        self.claw.emit("approval", approval = request.view())

    async def approval_settled(self, request: "ApprovalRequest") -> None:
        self.claw.emit("approval_settled", key = request.key, outcome = request.outcome, by = request.by)

    def status(self) -> dict[str, Any]:
        return {}


def _keep_notice(entry: dict) -> None:
    notices = store.get_state(NOTICES_KEY, [])
    store.set_state(NOTICES_KEY, [*notices, entry][-NOTICES_KEEP:])


def _drop_kind(kind: str) -> list[str]:
    notices = store.get_state(NOTICES_KEY, [])
    kept = [item for item in notices if item.get("kind") != kind]
    if len(kept) != len(notices):
        store.set_state(NOTICES_KEY, kept)
    return [item["id"] for item in notices if item.get("kind") == kind]


def recent_notices() -> list[dict]:
    return store.get_state(NOTICES_KEY, [])


def dismiss_notice(notice_id: str) -> bool:
    notices = store.get_state(NOTICES_KEY, [])
    kept = [item for item in notices if item.get("id") != notice_id]
    store.set_state(NOTICES_KEY, kept)
    return len(kept) != len(notices)
