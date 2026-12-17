# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MCP servers for the claw: the owner's selection reaches Studio's request as a server scope,
for chat and for jobs; servers that went away are dropped; unreachable ones never cost the owner
an answer; trusted ones never ask; and their sessions close with the conversation or run."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from core.claw import config as claw_config
from core.claw import engine, store
from core.claw.channels.base import Inbound
from core.claw.engine import TurnFailed
from storage import mcp_servers_db

from .test_claw_service import _job_finished, _run_job, _sent, _texts, claw, fake  # noqa: F401

UNREACHABLE = (
    "No tools are available from the selected MCP servers. "
    "Check that they are enabled and reachable."
)


async def _until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


def _inbound_statuses() -> list[str]:
    with store.connect() as conn:
        return [r["status"] for r in conn.execute("SELECT status FROM claw_inbound")]


def _window(service, text: str):
    return service.receive(
        Inbound(
            channel = "studio",
            key = f"studio:{uuid.uuid4()}",
            text = text,
            sent_at = store.now_ms(),
        )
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
    """Save an MCP selection as the window's settings do, and let the running claw take it."""
    config = claw_config.load_config(apply_env = False)
    config["mcp"] = {"chat": [], "jobs": [], "trusted": [], **mcp}
    claw_config.save_config(config)
    await service.apply_settings({"mcp": config["mcp"]})


@pytest.fixture()
def recorded(claw, monkeypatch):
    """The claw fixture, with each run_turn call's arguments kept."""
    service, script, fake = claw
    calls: list[dict] = []

    async def run_turn(app, **kwargs):
        calls.append(kwargs)
        return await script(app, **kwargs)

    monkeypatch.setattr(engine, "run_turn", run_turn)
    return service, script, fake, calls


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
    for call in job_calls:  # the run and its nudge
        assert call["private_attrs"] == {"_scheduled_mcp_server_ids": frozenset({"fs"})}
        assert call["tool_fields"]["mcp_enabled"] is True
    # The run's thread is not used again: its MCP sessions close with it.
    started = next(
        e for e in service.events.recent() if e["type"] == "job_run" and e["phase"] == "started"
    )
    assert closed == [started["thread_id"]]


@pytest.mark.asyncio
async def test_the_engine_puts_the_scope_on_studios_request(monkeypatch):
    """engine.run_turn sets the ids on the validated request, where Studio's chat route reads
    them; without them the request carries no scope (which would mean every server)."""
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
async def test_the_engine_reports_unreachable_servers_as_mcp_unavailable(monkeypatch):
    """Studio's chat route refuses a request whose selected servers offer no tools; the claw reads
    that refusal as mcp_unavailable."""
    from routes import inference as inference_routes

    async def producer(payload, request, current_subject, *, cancel_on_disconnect):
        await inference_routes._select_request_tools(
            payload, tools_on = True, mcp_allowed = True, ui_events = False
        )
        pytest.fail("the selected servers offer no tools: the route must refuse")

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    with pytest.raises(TurnFailed) as failure:
        await engine.run_turn(
            SimpleNamespace(state = SimpleNamespace()),
            run_id = str(uuid.uuid4()),
            owner_subject = "unsloth",
            messages = [{"role": "user", "content": "hi"}],
            tool_fields = {"enable_tools": True, "enabled_tools": [], "mcp_enabled": True},
            model = None,
            timezone = "UTC",
            cancel_event = threading.Event(),
            timeout_s = 30,
            private_attrs = {"_scheduled_mcp_server_ids": frozenset({"missing"})},
        )
    assert failure.value.code == "mcp_unavailable"
    assert UNREACHABLE.split(".")[0] in failure.value.message


@pytest.mark.asyncio
async def test_an_empty_selection_sends_no_mcp(recorded):
    service, script, fake, calls = recorded
    _server("gh", "GitHub")
    await _select(service, chat = [], jobs = ["gh"])
    await _window(service, "hello")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert calls[-1]["private_attrs"] is None
    assert calls[-1]["tool_fields"]["mcp_enabled"] is False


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
    # Every selected server gone: no MCP at all, never the unscoped request (every server).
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
    # A window message: the notice shows in the window only.
    seq = len(fake.sent)
    await _window(service, "and pull requests?")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert len(calls) == 4
    notices = [n["text"] for n in service.status()["notices"]]
    # The window words it for itself; Telegram's text above is unchanged.
    assert notices.count("Couldn't reach the MCP server GitHub, so this reply doesn't use it.") == 2
    assert [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"] == []


@pytest.mark.asyncio
async def test_a_job_with_unreachable_servers_fails_with_mcp_unavailable(recorded):
    from core.claw import jobs

    service, script, fake, calls = recorded
    _server("gh", "GitHub")
    await _select(service, jobs = ["gh"])
    script.reply = lambda messages, context, thread: TurnFailed("mcp_unavailable", UNREACHABLE)
    jobs.manage({"action": "add", "name": "triage", "schedule": "every 1h", "goal": "x"}, "UTC")
    _run_job(service, "triage")
    finished = await _job_finished(service, "triage", 1)
    assert finished[-1]["status"] == "failed"
    assert len(calls) == 1  # no second try without the servers
    run = store.recent_runs(store.get_job("triage")["id"], 1)[0]
    assert run["status"] == "failed" and run["errorCode"] == "mcp_unavailable"
    out = await _sent(fake, 0, predicate = lambda o: any("triage failed" in t for t in _texts(o)))
    assert any(t.startswith("[claw] Job triage failed (mcp_unavailable)") for t in _texts(out))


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
    assert rule("mcp__old__delete_repo", {"repo": "x"}) is True  # trust left with the server
    # Through Studio's gate, as the tool loop asks it.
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
