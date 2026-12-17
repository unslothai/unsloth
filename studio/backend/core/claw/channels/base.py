# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a channel is to the claw: a way the owner reaches it (Telegram, the Claw window in
Studio). Every channel feeds one inbound queue and one conversation; a push channel (one that
delivers to the owner's device) also has a durable outbox. A new platform is one Channel subclass,
a config block and a status block."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Optional

if TYPE_CHECKING:
    from core.claw.approvals import ApprovalRequest


@dataclass(frozen = True)
class Inbound:
    """One owner message as a channel received it."""

    channel: str
    # Idempotency: the same key arriving twice is queued once ("tg:<bot>:<update>", "studio:<id>").
    key: str
    text: str
    files: list[dict] = field(default_factory = list)
    reply_to: Optional[dict] = None
    sent_at: int = 0
    # Channel-specific: Telegram's {"bot_id", "chat_id", "message_id"}.
    address: dict = field(default_factory = dict)
    # Telegram albums arrive as one update per photo: wait this long so one turn sees them all.
    settle_s: float = 0.0


@dataclass(frozen = True)
class Outgoing:
    """Something for the owner, before a channel renders it."""

    kind: str  # "reply" | "notice" | "delivery" | "owner" (the owner's message from `channel`)
    text: str
    files: tuple[dict, ...] = ()  # {"path", "caption"} as send_file collects them
    source: str = "reply"  # "reply" | "job <slug>" | "heartbeat" | "notice" | "message"
    channel: str = ""  # kind "owner": the channel the owner wrote on


class ChannelUnreachable(Exception):
    """The owner cannot be reached now: this channel's outbox waits and tries again later."""


class ChannelRefused(Exception):
    """The platform refused this one step (a bad request, a file too large): report it, skip it."""


class Channel:
    name: ClassVar[str]
    # True: delivers to the owner's device through the durable outbox, and follows every chat turn
    # while bound (the owner's messages from other channels, typing, interim texts, the reply).
    # False: the owner reads the conversation itself.
    pushes: ClassVar[bool]

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def bound(self) -> bool:
        """Whether the owner can be reached through this channel now."""
        return False

    def address(self) -> dict:
        """The binding outbox rows are written for (Telegram: bot and chat)."""
        return {}

    def owns(self, row: dict) -> bool:
        """Whether an outbox row was written for the current binding."""
        return True

    def render(self, out: Outgoing) -> list[dict]:
        """Outbox steps for `out`; [] sends nothing."""
        return []

    async def send_step(self, row: dict, step: dict) -> None:
        """Send one outbox step; raises ChannelUnreachable or ChannelRefused."""

    async def notice(
        self,
        text: str,
        markdown: bool = False,
        kind: str = "info",
        action: Optional[str] = None,
    ) -> None:
        """A system line for the owner, best effort. `kind` ("turn", "model", "info") lets a
        channel that keeps notices drop them once they stop being true; `action` ("retry") is
        what the owner can do about it."""

    async def typing(self, on: bool) -> None:
        pass

    async def queued_while_busy(self, minutes: int, approval_pending: bool) -> None:
        """A message arrived while a long turn runs."""

    async def ask_approval(self, request: "ApprovalRequest") -> None:
        pass

    async def approval_settled(self, request: "ApprovalRequest") -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {}
