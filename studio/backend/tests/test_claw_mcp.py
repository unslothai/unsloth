# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MCP servers for the claw: the owner's selection reaches Studio's request as a server scope."""

from __future__ import annotations

import asyncio
import threading
import uuid
from types import SimpleNamespace

import pytest

from core.claw import config as claw_config
from core.claw import engine, store
from core.claw.engine import TurnFailed
from storage import mcp_servers_db

from .test_claw_service import (  # noqa: F401
    _inbound_statuses,
    _job_finished,
    _run_job,
    _sent,
    _texts,
    _until,
    _window,
    claw,
    fake,
    recorded,
)

UNREACHABLE = (
    "No tools are available from the selected MCP servers. "
    "Check that they are enabled and reachable."
)


def _server(
    server_id: str,
    name: str,
    enabled: bool = True,
) -> None:
    mcp_servers_db.create_server(
        server_id, name, f"https://{server_id}.example/mcp", is_enabled = enabled
    )


async def _select(service, **mcp) -> None:
    config = claw_config.load_config(apply_env = False)
    config["mcp"] = {"chat": [], "jobs": [], "trusted": [], **mcp}
    claw_config.save_config(config)
    await service.apply_settings({"mcp": config["mcp"]})


@pytest.mark.asyncio
async def test_chat_and_jobs_send_their_own_servers(recorded, monkeypatch):
    from core.claw import jobs
    from core.inference import tools as inference_tools

    service, script, fake, calls = recorded
    closed: list[str] = []
    monkeypatch.setattr(inference_tools, "close_mcp_thread_sessions", closed.append)
    _server("gh", "GitHub")
    _server("fs", "Files")
    await _select(service, chat = ["gh"], jobs = ["fs"])
    await _window(service, "open issues?")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    chat = calls[-1]
    assert chat["private_attrs"] == {"_scheduled_mcp_server_ids": frozenset({"gh"})}
    assert chat["tool_fields"]["mcp_enabled"] is True
    jobs.manage({"action": "add", "name": "triage", "schedule": "every 1h", "goal": "x"}, "UTC")
    _run_job(service, "triage")
    assert await _job_finished(service, "triage", 1)
    job_calls = [call for call in calls if call["claw_context"].kind == "job"]
    assert job_calls
    for call in job_calls:
        assert call["private_attrs"] == {"_scheduled_mcp_server_ids": frozenset({"fs"})}
        assert call["tool_fields"]["mcp_enabled"] is True
    started = next(
        e for e in service.events.recent() if e["type"] == "job_run" and e["phase"] == "started"
    )
    assert closed == [started["thread_id"]]


@pytest.mark.asyncio
async def test_the_engine_puts_the_scope_on_studios_request(monkeypatch):
    from fastapi.responses import JSONResponse

    from routes import inference as inference_routes

    seen: list = []

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        seen.append(payload)
        message = {"role": "assistant", "content": "done"}
        return JSONResponse(
            {"model": "m", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
        )

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)

    async def turn(mcp: bool):
        return await engine.run_turn(
            SimpleNamespace(state = SimpleNamespace()),
            run_id = str(uuid.uuid4()),
            owner_subject = "unsloth",
            messages = [{"role": "user", "content": "hi"}],
            tool_fields = {
                "enable_tools": True,
                "enabled_tools": ["web_search"],
                "mcp_enabled": mcp,
            },
            model = None,
            timezone = "UTC",
            cancel_event = threading.Event(),
            timeout_s = 30,
            private_attrs = {"_scheduled_mcp_server_ids": frozenset({"gh"})} if mcp else None,
        )

    assert (await turn(True)).content == "done"
    assert seen[-1].mcp_enabled is True
    assert seen[-1]._scheduled_mcp_server_ids == frozenset({"gh"})
    await turn(False)
    assert seen[-1].mcp_enabled is False
    assert getattr(seen[-1], "_scheduled_mcp_server_ids", None) is None


@pytest.mark.asyncio
async def test_removed_and_disabled_servers_are_filtered(recorded):
    service, script, fake, calls = recorded
    _server("gh", "GitHub")
    _server("off", "Paused", enabled = False)
    _server("gone", "Removed")
    await _select(service, chat = ["gone", "gh", "off", "never-existed"])
    mcp_servers_db.delete_server("gone")
    await _window(service, "first")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert calls[-1]["private_attrs"] == {"_scheduled_mcp_server_ids": frozenset({"gh"})}
    mcp_servers_db.update_server("gh", {"is_enabled": False})
    await _window(service, "second")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert calls[-1]["private_attrs"] is None
    assert calls[-1]["tool_fields"]["mcp_enabled"] is False


@pytest.mark.asyncio
async def test_unreachable_servers_answer_without_them_once_with_a_notice(recorded):
    service, script, fake, calls = recorded
    _server("gh", "GitHub")
    await _select(service, chat = ["gh"])

    def reply(messages, context, thread):
        if context.mcp:
            return TurnFailed("mcp_unavailable", UNREACHABLE)
        return "answered without MCP"

    script.reply = reply
    fake.inject_text("open issues?")
    out = await _sent(fake, 0, count = 2, predicate = lambda o: "answered without MCP" in _texts(o))
    assert _texts(out) == [
        "[claw] MCP servers unreachable (GitHub): answered without them.",
        "answered without MCP",
    ]
    assert [call["private_attrs"] for call in calls] == [
        {"_scheduled_mcp_server_ids": frozenset({"gh"})},
        None,
    ]
    assert calls[-1]["tool_fields"]["mcp_enabled"] is False
    seq = len(fake.sent)
    await _window(service, "and pull requests?")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert len(calls) == 4
    notices = [n["text"] for n in service.status()["notices"]]
    assert notices.count("Couldn't reach the MCP server GitHub, so this reply doesn't use it.") == 2
    out = await _sent(fake, seq, count = 3)
    assert _texts(out) == [
        "<b>You, in Unsloth Studio:</b>\n<blockquote>and pull requests?</blockquote>",
        "[claw] MCP servers unreachable (GitHub): answered without them.",
        "answered without MCP",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["risky", "all"])
async def test_trusted_servers_never_ask(claw, mode):
    from state import tool_policy

    service, script, fake = claw
    _server("gh", "GitHub")
    _server("fs", "Files")
    _server("old", "Removed later")
    service.config["approvals"] = {**service.config["approvals"], "mode": mode}
    service.config["mcp"] = {"chat": ["gh", "fs"], "jobs": [], "trusted": ["gh", "old"]}
    mcp_servers_db.delete_server("old")
    rule = service.confirmation_rule("chat")
    assert rule("mcp__gh__delete_repo", {"repo": "x"}) is False
    assert rule("mcp__gh__get_issue", {"number": 1}) is False
    assert rule("mcp__fs__delete_file", {"path": "x"}) is True
    assert rule("mcp__old__delete_repo", {"repo": "x"}) is True
    token = tool_policy.confirmation_override.set(rule)
    try:
        asks = tool_policy.needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "off",
            name = "mcp__gh__delete_repo",
            arguments = {"repo": "x"},
            is_high_risk = lambda n, a: True,
            never_needs = lambda n: False,
        )
    finally:
        tool_policy.confirmation_override.reset(token)
    assert asks is False


@pytest.mark.asyncio
async def test_new_closes_the_old_conversations_mcp_sessions(claw, monkeypatch):
    from core.claw import conversation
    from core.inference import mcp_client

    service, script, fake = claw
    matchers: list = []
    monkeypatch.setattr(mcp_client, "close_mcp_scopes", matchers.append)
    old = await asyncio.to_thread(service.conversation.ensure_thread)
    replies: list[str] = []

    async def reply(line, markdown = False):
        replies.append(line)

    await service.run_command("studio", "/new", reply)
    new = store.get_state(conversation.THREAD_STATE_KEY)
    assert new != old and len(matchers) == 1
    matches = matchers[0]
    assert matches(f"s=project-1:t={old}")
    assert not matches(f"s=project-1:t={new}")
