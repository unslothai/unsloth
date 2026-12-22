# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Optional

if TYPE_CHECKING:
    from core.claw.approvals import ApprovalRequest


@dataclass(frozen = True)
class Inbound:
    channel: str
    key: str
    text: str
    files: list[dict] = field(default_factory = list)
    reply_to: Optional[dict] = None
    sent_at: int = 0
    address: dict = field(default_factory = dict)
    settle_s: float = 0.0


@dataclass(frozen = True)
class Outgoing:
    kind: str  # "reply" | "notice" | "delivery" | "owner" (the owner's message from `channel`)
    text: str
    files: tuple[dict, ...] = ()
    source: str = "reply"
    channel: str = ""


class ChannelUnreachable(Exception):
    """The owner cannot be reached now: this channel's outbox waits and tries again later."""


class ChannelRefused(Exception):
    """The platform refused this one step (a bad request, a file too large): report it, skip it."""


class Channel:
    name: ClassVar[str]
    pushes: ClassVar[bool]

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def bound(self) -> bool:
        return False

    def address(self) -> dict:
        return {}

    def owns(self, row: dict) -> bool:
        return True

    def render(self, out: Outgoing) -> list[dict]:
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
        """A system line for the owner, best effort."""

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
