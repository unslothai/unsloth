# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw approvals: the claw's own confirmation rule, how long its turns wait for an answer, and
the broker that routes each request to the Claw window and Telegram."""

from __future__ import annotations

import asyncio
import threading
import time

import anyio
import pytest

from core.inference import studio_tool_loop as loop_mod
from state import tool_approvals, tool_policy

from .test_studio_tool_loop import _DONE, FakeTransport, _events, _run, _sse, _tool, executed  # noqa: F401


def _ask(
    name,
    arguments = None,
    **policy,
):
    fields = {
        "confirm_tool_calls": True,
        "bypass_permissions": False,
        "permission_mode": "off",
        "name": name,
        "arguments": arguments or {},
        "is_high_risk": lambda n, a: False,
        "never_needs": lambda n: False,
    }
    fields.update(policy)
    return tool_policy.needs_tool_confirmation(**fields)


def _rule(name, arguments):
    if name == "edit_file":
        return False
    if name.startswith("mcp__"):
        return True
    return None


def test_the_override_decides_before_the_studio_rules():
    token = tool_policy.confirmation_override.set(_rule)
    try:
        # Asks although off mode would not, and despite full access.
        assert _ask("mcp__github__create_issue") is True
        assert _ask("mcp__github__create_issue", bypass_permissions = True) is True
        # Never asks although every call asks in "ask" mode.
        assert _ask("edit_file", permission_mode = "ask") is False
        # None falls back to Studio's own rule.
        assert _ask("web_search", permission_mode = "ask") is True
        assert _ask("web_search") is False
    finally:
        tool_policy.confirmation_override.reset(token)
    assert _ask("mcp__github__create_issue") is False


def test_without_confirm_tool_calls_nothing_asks():
    token = tool_policy.confirmation_override.set(_rule)
    try:
        assert _ask("mcp__github__create_issue", confirm_tool_calls = False) is False
    finally:
        tool_policy.confirmation_override.reset(token)


def test_the_override_reaches_tool_threads():
    """The tool loops call the gate from worker threads; both thread helpers copy the context."""

    async def main():
        token = tool_policy.confirmation_override.set(_rule)
        try:
            via_anyio = await anyio.to_thread.run_sync(lambda: _ask("mcp__x__y"))
            via_asyncio = await asyncio.to_thread(lambda: _ask("mcp__x__y"))
            task = await asyncio.create_task(
                asyncio.to_thread(lambda: _ask("edit_file", permission_mode = "ask"))
            )
        finally:
            tool_policy.confirmation_override.reset(token)
        return via_anyio, via_asyncio, task

    assert asyncio.run(main()) == (True, True, False)


def _slot(approval_id = "ap-1"):
    return tool_approvals.begin_tool_decision("s1", approval_id)


def test_an_attended_wait_asks_even_inside_unattended_work():
    from core.inference.llama_keepwarm import unattended_activity

    cancel = threading.Event()
    cancel.approval_timeout_s = 5
    slot = _slot()
    threading.Timer(
        0.3, lambda: tool_approvals.resolve_tool_decision("ap-1", "allow", "s1")
    ).start()
    with unattended_activity():
        assert tool_approvals.wait_tool_decision(slot, "ap-1", cancel) == "allow"
    assert tool_approvals.decision_reason(slot) == tool_approvals.DECISION_ANSWERED


def test_an_attended_wait_expires_at_its_own_timeout():
    from core.inference.llama_keepwarm import unattended_activity

    cancel = threading.Event()
    cancel.approval_timeout_s = 1
    slot = _slot()
    started = time.monotonic()
    with unattended_activity():
        assert tool_approvals.wait_tool_decision(slot, "ap-1", cancel) == "deny"
    assert 0.9 <= time.monotonic() - started < 3
    reason = tool_approvals.decision_reason(slot)
    assert reason == tool_approvals.DECISION_EXPIRED
    assert (
        tool_approvals.denied_tool_message(reason) == tool_approvals.TOOL_APPROVAL_EXPIRED_MESSAGE
    )


def test_a_refusing_run_is_denied_at_once_with_its_own_message():
    cancel = threading.Event()
    cancel.approval_refuse = True
    cancel.approval_timeout_s = 600
    slot = _slot()
    started = time.monotonic()
    assert tool_approvals.wait_tool_decision(slot, "ap-1", cancel) == "deny"
    assert time.monotonic() - started < 0.5
    reason = tool_approvals.decision_reason(slot)
    assert reason == tool_approvals.DECISION_REFUSED
    assert tool_approvals.denied_tool_message(reason) == tool_approvals.TOOL_REFUSED_MESSAGE
    # The slot is gone: a late answer is stale.
    assert tool_approvals.resolve_tool_decision("ap-1", "allow", "s1") is False


def test_unattended_work_without_the_claw_attributes_is_still_refused():
    from core.inference.llama_keepwarm import unattended_activity

    slot = _slot()
    with unattended_activity():
        assert tool_approvals.wait_tool_decision(slot, "ap-1", threading.Event()) == "deny"
    assert tool_approvals.decision_reason(slot) == tool_approvals.DECISION_UNATTENDED


def test_the_tool_loop_follows_the_claw_rule(executed, monkeypatch):  # noqa: F811
    """In auto mode Studio would ask for the high-risk python call; the claw's rule says no, and
    asks for the MCP call Studio would let through."""
    slots: list = []
    monkeypatch.setattr(
        loop_mod,
        "begin_tool_decision",
        lambda session, approval: slots.append(approval) or object(),
    )
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "allow"
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    ids = iter(["ap-python", "ap-mcp"])
    monkeypatch.setattr(loop_mod, "new_approval_id", lambda: next(ids))

    def rule(name, arguments):
        return name.startswith("mcp__")

    calls = [
        {"index": 0, "id": "c1", "function": {"name": "python", "arguments": "{}"}},
        {"index": 1, "id": "c2", "function": {"name": "mcp__gh__get_issue", "arguments": "{}"}},
    ]
    transport = FakeTransport(
        [
            [_sse({"tool_calls": calls}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    token = tool_policy.confirmation_override.set(rule)
    try:
        lines = _run(
            transport,
            tools = [_tool("python"), _tool("mcp__gh__get_issue")],
            permission_mode = "auto",
            confirm_calls = True,
        )
    finally:
        tool_policy.confirmation_override.reset(token)
    gated = {e["tool_name"]: e["awaiting_confirmation"] for e in _events(lines, "tool_start")}
    assert gated == {"python": False, "mcp__gh__get_issue": True}
    assert len(slots) == 1
    assert sorted(call["name"] for call in executed) == ["mcp__gh__get_issue", "python"]
