# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool approvals for the claw: which calls ask the owner first, and where the question goes.

Studio's own tool loop parks a call that needs approval and announces it in the turn's stream; the
broker sees that frame, shows the request in the Claw window and, when that is where the owner is,
on Telegram with Allow and Deny buttons. The first answer wins (Studio's approval slot decides)."""

from __future__ import annotations

import asyncio
import html
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from loggers import get_logger

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

# Telegram goes unasked for a window turn only while a Studio tab listened this recently.
VIEWER_GRACE_S = 15.0
SUMMARY_CHARS = 600
# Outcomes kept on a settled request, so a late press or tray click reads it.
SETTLED_KEEP_S = 600


def claw_confirmation_rule(
    mode: str,
    full_access: bool,
    workspace_dir: Optional[str],
    trusted_prefixes: tuple[str, ...] = (),
) -> Callable[[str, Any], Optional[bool]]:
    """The claw's rule for state.tool_policy.confirmation_override: True asks, False runs, None
    leaves it to Studio's off-mode rule. "risky" asks only where the sandbox does not protect."""
    from core.inference.tools import is_always_safe_tool, is_high_risk_tool_call

    def rule(name: str, arguments: Any) -> Optional[bool]:
        args = arguments if isinstance(arguments, dict) else {}
        if mode == "never":
            # In the sandbox, Studio still runs an unasked high-risk python or terminal call only
            # under OS isolation (requires_os_isolation), and refuses it without.
            return False
        if name == "web_search":
            return mode == "all" and bool(args.get("url"))
        if is_always_safe_tool(name):
            return False
        if name.startswith("mcp__"):
            if any(name.startswith(prefix) for prefix in trusted_prefixes):
                return False
            return True if mode == "all" else _risky(is_high_risk_tool_call, name, args)
        if mode == "all":
            return True
        if name == "edit_file":
            # Sandboxed edits are confined to the workspace.
            return full_access and not _inside(args, workspace_dir)
        if name in ("python", "terminal"):
            return _risky(is_high_risk_tool_call, name, args) if full_access else None
        return True

    return rule


def _risky(check, name: str, args: dict) -> bool:
    try:
        return bool(check(name, args))
    except Exception:
        return True


def _inside(args: dict, workspace_dir: Optional[str]) -> bool:
    raw = args.get("path") or args.get("file_path") or args.get("filename")
    if not isinstance(raw, str) or not raw.strip() or not workspace_dir:
        return False
    root = os.path.realpath(workspace_dir)
    path = os.path.expanduser(raw.strip())
    if not os.path.isabs(path):
        path = os.path.join(root, path)
    real = os.path.realpath(path)
    return real == root or real.startswith(root + os.sep)


def trusted_prefixes(server_ids: list[str]) -> tuple[str, ...]:
    """Tool name prefixes of the trusted MCP servers that still exist."""
    if not server_ids:
        return ()
    from core.inference.tools import _mcp_tool_prefix
    from storage import mcp_servers_db

    wanted = set(server_ids)
    return tuple(
        _mcp_tool_prefix(server)
        for server in mcp_servers_db.list_servers()
        if server.get("id") in wanted
    )


def summarize(tool: str, arguments: Any) -> str:
    """One plain line about a call, for a phone: the command, the code's start, the URL, or the
    path."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool == "terminal":
        text = str(args.get("command") or args.get("cmd") or "")
    elif tool == "python":
        text = str(args.get("code") or "").strip()
        lines = text.splitlines()
        text = "\n".join(lines[:6]) + ("\n..." if len(lines) > 6 else "")
    elif tool == "web_search":
        text = str(args.get("url") or args.get("query") or "")
    elif tool == "edit_file":
        text = str(args.get("path") or args.get("file_path") or "")
    elif tool.startswith("mcp__"):
        _, server, call = (tool.split("__", 2) + ["", ""])[:3]
        body = json.dumps(args, ensure_ascii = False)
        text = f"{server} / {call} {body}"
    else:
        text = json.dumps(args, ensure_ascii = False)
    text = text.strip()
    return text if len(text) <= SUMMARY_CHARS else text[: SUMMARY_CHARS - 3] + "..."


@dataclass
class TurnInfo:
    """What the broker needs about the turn a frame came from."""

    origin: str  # "chat" | "job:<slug>" | "heartbeat"
    thread_id: str
    run_id: Optional[str]
    origins: list[str]
    timeout_s: float
    refuse: bool
    user_text: str = ""


@dataclass
class ApprovalRequest:
    key: str
    kind: str  # "tool" | "browser"
    approval_id: Optional[str]
    session_id: str
    tool: str
    summary: str
    host_access: bool
    origin: str
    thread_id: str
    run_id: Optional[str]
    tool_call_id: Optional[str]
    browser: Optional[dict]
    created_at: int
    expires_at: int
    prompts: dict = field(default_factory = dict)
    asked: list = field(default_factory = list)
    outcome: Optional[str] = None
    by: Optional[str] = None
    # Who answered through the broker, before the run confirms it.
    answering: Optional[str] = None

    def view(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "tool": self.tool,
            "summary": self.summary,
            "origin": self.origin,
            "host_access": self.host_access,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "tool_call_id": self.tool_call_id,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "outcome": self.outcome,
            "by": self.by,
        }


class ApprovalBroker:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.requests: dict[str, ApprovalRequest] = {}
        self._by_call: dict[str, str] = {}

    def pending(self) -> list[ApprovalRequest]:
        return [r for r in self.requests.values() if r.outcome is None]

    def pending_for(self, thread_id: Optional[str]) -> bool:
        return any(r.thread_id == thread_id for r in self.pending())

    def _new_key(self) -> str:
        while True:
            key = secrets.token_urlsafe(6)[:8]
            if key not in self.requests:
                return key

    def on_frame(self, event: dict, turn: TurnInfo) -> None:
        """A frame of a claw turn: a parked call opens a request; its approval or end settles it."""
        tool = event if isinstance(event.get("type"), str) else event.get("_toolEvent")
        if not isinstance(tool, dict):
            return
        kind = tool.get("type")
        call_id = tool.get("tool_call_id")
        if kind == "tool_start" and tool.get("awaiting_confirmation") and tool.get("approval_id"):
            if turn.refuse:
                return  # refused at once; nobody is asked
            self.open_tool(tool, turn)
        elif kind in ("tool_approved", "tool_end") and call_id:
            key = self._by_call.pop(f"{turn.thread_id}:{call_id}", None)
            if key is None:
                return
            if kind == "tool_approved":
                outcome = "allowed"
            else:
                outcome = _outcome_of(str(tool.get("result") or ""))
            request = self.requests.get(key)
            by = (request.answering if request else None) or "studio"
            self.claw.spawn(self.settle(key, outcome, by), "claw-approval-settle")

    def open_tool(self, tool: dict, turn: TurnInfo) -> ApprovalRequest:
        from core.claw import workspace
        from state.tool_approvals import tool_decision_grants_host_access

        session = workspace.session_id() or ""
        approval_id = str(tool["approval_id"])
        now = int(time.time() * 1000)
        request = ApprovalRequest(
            key = self._new_key(),
            kind = "tool",
            approval_id = approval_id,
            session_id = session,
            tool = str(tool.get("tool_name") or "tool"),
            summary = summarize(str(tool.get("tool_name") or ""), tool.get("arguments")),
            host_access = tool_decision_grants_host_access(approval_id, session),
            origin = turn.origin,
            thread_id = turn.thread_id,
            run_id = turn.run_id,
            tool_call_id = tool.get("tool_call_id"),
            browser = None,
            created_at = now,
            expires_at = now + int(turn.timeout_s * 1000),
        )
        self.requests[request.key] = request
        if request.tool_call_id:
            self._by_call[f"{turn.thread_id}:{request.tool_call_id}"] = request.key
        self.claw.spawn(self.route(request, turn.origins), "claw-approval-ask")
        return request

    def open_browser(self, question: dict, turn: Optional[TurnInfo]) -> Optional[ApprovalRequest]:
        """None when the turn's runs refuse what needs approval: nobody is asked."""
        if turn is not None and turn.refuse:
            return None
        now = int(time.time() * 1000)
        timeout = turn.timeout_s if turn else self.claw.approval_timeout_s("chat")
        prompt = str(question.get("prompt") or question.get("ask") or "").strip()
        host = str(question.get("host") or "").strip()
        request = ApprovalRequest(
            key = self._new_key(),
            kind = "browser",
            approval_id = None,
            session_id = "",
            tool = "browser",
            summary = (prompt or f"{question.get('ask')} {host}".strip())[:SUMMARY_CHARS],
            host_access = False,
            origin = turn.origin if turn else "chat",
            thread_id = turn.thread_id if turn else "",
            run_id = turn.run_id if turn else None,
            tool_call_id = None,
            browser = {
                "host_id": question.get("host_id"),
                "question_id": question.get("question_id"),
                "ask": question.get("ask"),
                "host": host,
            },
            created_at = now,
            expires_at = now + int(timeout * 1000),
        )
        self.requests[request.key] = request
        self.claw.spawn(self.route(request, turn.origins if turn else []), "claw-approval-ask")
        return request

    def _wants_telegram(self, request: ApprovalRequest, origins: list[str]) -> bool:
        return (
            "telegram" in origins
            or request.origin != "chat"
            or not self.claw.events.viewer_seen_within(VIEWER_GRACE_S)
        )

    async def route(self, request: ApprovalRequest, origins: list[str]) -> None:
        for channel in self.claw.channels:
            if channel.pushes:
                if not channel.bound() or not self._wants_telegram(request, origins):
                    continue
            try:
                await channel.ask_approval(request)
                request.asked.append(channel.name)
            except Exception:
                logger.exception("claw: could not ask %s for an approval", channel.name)
        if request.outcome is not None:
            # Settled while it was being asked (an instant answer): tidy what was just sent.
            await self._tell_settled(request)

    async def decide(self, key: str, decision: str, by: str) -> str:
        """An answer from the window's tray or a Telegram button: "done", "stale" or
        "studio_only" (a call that would reach files outside the sandbox)."""
        from state.tool_approvals import resolve_tool_decision
        from utils.account_context import run_as

        request = self.requests.get(key)
        if request is None or request.outcome is not None:
            return "stale"
        if decision not in ("allow", "deny"):
            return "stale"
        if request.kind == "browser":
            self.claw.emit(
                "approval_settled",
                key = key,
                outcome = "allowed" if decision == "allow" else "denied",
                by = by,
                decision = decision,
                browser = request.browser,
            )
            await self.settle(key, "allowed" if decision == "allow" else "denied", by)
            return "done"
        if request.host_access and by != "studio" and decision == "allow":
            return "studio_only"
        if request.answering is not None:
            # Answered already; the run has not confirmed it yet. A late answer must not take
            # over who the outcome names.
            return "stale"
        request.answering = by
        resolved = await asyncio.to_thread(
            run_as,
            self.claw.account,
            resolve_tool_decision,
            request.approval_id,
            decision,
            request.session_id,
        )
        if not resolved:
            request.answering = None
            return "stale"
        if decision == "deny":
            # The run reports the denial as the call's end; settle now so the buttons go at once.
            await self.settle(key, "denied", by)
        return "done"

    async def settle(self, key: str, outcome: str, by: Optional[str]) -> None:
        request = self.requests.get(key)
        if request is None or request.outcome is not None:
            return
        request.outcome = outcome
        request.by = by
        await self._tell_settled(request)
        self._forget_old()

    async def _tell_settled(self, request: ApprovalRequest) -> None:
        for channel in self.claw.channels:
            if channel.name in request.asked or not channel.pushes:
                try:
                    await channel.approval_settled(request)
                except Exception:
                    logger.exception("claw: could not settle an approval on %s", channel.name)

    def expire_turn(
        self,
        thread_id: Optional[str],
        chat_only: bool = True,
    ) -> None:
        for request in self.pending():
            if request.thread_id == thread_id and (request.origin == "chat" or not chat_only):
                self.claw.spawn(self.settle(request.key, "cancelled", None), "claw-approval-cancel")

    async def expire_all(self) -> None:
        for request in self.pending():
            await self.settle(request.key, "cancelled", None)

    def _forget_old(self) -> None:
        cutoff = int(time.time() * 1000) - SETTLED_KEEP_S * 1000
        for key, request in list(self.requests.items()):
            if request.outcome is not None and request.created_at < cutoff:
                self.requests.pop(key, None)


def _outcome_of(result: str) -> str:
    from state.tool_approvals import (
        TOOL_APPROVAL_EXPIRED_MESSAGE,
        TOOL_REFUSED_MESSAGE,
        TOOL_REJECTED_MESSAGE,
    )

    if result.startswith(TOOL_APPROVAL_EXPIRED_MESSAGE):
        return "expired"
    if result.startswith(TOOL_REJECTED_MESSAGE) or result.startswith(TOOL_REFUSED_MESSAGE):
        return "denied"
    return "allowed"


def telegram_prompt(request: ApprovalRequest) -> str:
    """The approval question as Telegram HTML."""
    lines = ["Approve this action?", f"<code>{html.escape(_label(request))}</code>"]
    if request.origin.startswith("job:"):
        lines.append(f"Job: {html.escape(request.origin[4:])}")
    elif request.origin == "heartbeat":
        lines.append("Heartbeat check")
    if request.host_access:
        lines.append("Decide in Unsloth Studio: this reaches files outside the sandbox.")
    return "\n".join(lines)


def telegram_outcome(request: ApprovalRequest) -> str:
    where = {"studio": " in Studio", "telegram": " on Telegram"}.get(request.by or "", "")
    head = {
        "allowed": f"Allowed{where}",
        "denied": f"Denied{where}",
        "expired": "Expired: nobody answered in time",
        "cancelled": "Cancelled",
    }.get(request.outcome or "", "Settled")
    return f"{head}\n<code>{html.escape(_label(request))}</code>"


def _label(request: ApprovalRequest) -> str:
    if request.kind == "browser":
        return f"browser: {request.summary}"
    tool = request.tool
    if tool.startswith("mcp__"):
        tool = "MCP"
    return f"{tool}: {request.summary}"
