# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Browser use for the claw, through Studio's own browser panel in the open Claw window.

Studio's browser tools ask a chat tab to run each action and wait for its answer. For the claw
that tab is the Claw window: it registers as the host while it is open, the claw offers browser
tools only while one is live, and each action of a claw turn is forwarded to it. When the window
goes away, the actions it held fail at once instead of waiting out their timeout."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Optional

from loggers import get_logger

if TYPE_CHECKING:
    from core.claw.approvals import TurnInfo
    from core.claw.service import ClawService

logger = get_logger(__name__)

LEASE_S = 30.0
# How often a registered host's lease is checked, so a window that vanished without saying so
# lets its actions go within this, not at the next look at the hosts.
WATCH_S = 1.0
# The tools Chat offers with its browser toggle on (features/browser/agent/tools.ts
# BROWSER_AGENT_TOOLS); tests check the two lists match.
CLAW_BROWSER_TOOLS = (
    "browser_navigate",
    "browser_snapshot",
    "browser_find",
    "browser_click",
    "browser_move_mouse",
    "browser_drag",
    "browser_type",
    "browser_select",
    "browser_scroll",
    "browser_press_key",
    "browser_tabs",
    "browser_read_file",
    "browser_edit_file",
)
WINDOW_CLOSED = "The Claw window was closed, so the browser could not finish this action."


class BrowserHosts:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        # host id -> last heartbeat (monotonic)
        self._hosts: dict[str, float] = {}
        # host id -> {action id: session id}
        self._held: dict[str, dict[str, str]] = {}
        self._watch: Optional[asyncio.Task] = None

    def register(self, host_id: str) -> dict:
        """A Claw window registers (and later renews) itself; the newest live one hosts."""
        fresh = host_id not in self._hosts
        self._hosts.pop(host_id, None)
        self._hosts[host_id] = time.monotonic()
        if fresh:
            self.claw.emit("browser_host", live = True)
        if self._watch is None or self._watch.done():
            self._watch = self.claw.spawn(self._watch_leases(), "claw-browser-leases")
        return {"lease_s": int(LEASE_S)}

    async def _watch_leases(self) -> None:
        while self._hosts:
            await asyncio.sleep(WATCH_S)
            self.live()

    def unregister(self, host_id: str) -> None:
        if self._hosts.pop(host_id, None) is not None:
            self._release(host_id)
            self.claw.emit("browser_host", live = self.live() is not None)

    def live(self) -> Optional[str]:
        """The newest host whose lease holds; lapsed ones let their actions go."""
        now = time.monotonic()
        for host_id, seen in list(self._hosts.items()):
            if now - seen > LEASE_S:
                self._hosts.pop(host_id, None)
                self._release(host_id)
        return next(reversed(self._hosts), None) if self._hosts else None

    def on_frame(self, event: dict, turn: "TurnInfo") -> None:
        tool = event if isinstance(event.get("type"), str) else event.get("_toolEvent")
        if not isinstance(tool, dict) or tool.get("type") != "tool_output":
            return
        action = tool.get("browser_action")
        if not isinstance(action, dict):
            return
        host = self.live()
        action_id = str(action.get("id") or "")
        session = str(action.get("session_id") or "")
        if host is None:
            self._answer(action_id, session)
            return
        self._held.setdefault(host, {})[action_id] = session
        self.claw.emit(
            "browser_action",
            host_id = host,
            action = action,
            turn = {
                "run_key": turn.run_id or turn.thread_id,
                "thread_id": turn.thread_id,
                "kind": turn.origin,
                "user_text": turn.user_text,
                # "Ask before: Nothing" covers the browser too: its gate then asks nothing.
                "full_access": (self.claw.config.get("approvals") or {}).get("mode") == "never",
            },
        )

    def done(self, action_id: str) -> None:
        for held in self._held.values():
            held.pop(action_id, None)

    def _release(self, host_id: str) -> None:
        for action_id, session in (self._held.pop(host_id, None) or {}).items():
            self._answer(action_id, session)

    def _answer(self, action_id: str, session: str) -> None:
        from state.browser_actions import resolve_browser_action
        from utils.account_context import run_as
        try:
            run_as(
                self.claw.account,
                resolve_browser_action,
                action_id,
                {"ok": False, "error": WINDOW_CLOSED},
                session,
                self.claw.account.account_id,
            )
        except Exception:
            logger.exception("claw: could not end a browser action")
