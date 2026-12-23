# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.responses import JSONResponse

from core.claw import conversation, engine, jobs, store
from core.claw.engine import TurnFailed
from core.inference import mcp_client
from core.inference import tools as inference_tools
from routes import inference as inference_routes
from storage import mcp_servers_db

from .test_claw_service import _inbound_statuses, _job_finished, _run_job, _sent, _texts
from .test_claw_service import _until, _window, claw, fake, recorded  # noqa: F401

pytestmark = pytest.mark.asyncio


def _servers(*server_ids: str) -> None:
    for server_id in server_ids:
        url = f"https://{server_id}.example/mcp"
        mcp_servers_db.create_server(server_id, server_id.upper(), url, is_enabled = True)


def _scope(*server_ids: str) -> dict:
    return {"_scheduled_mcp_server_ids": frozenset(server_ids)}


def _asked_for(call: dict, *server_ids: str) -> bool:
    enabled = call["tool_fields"]["mcp_enabled"] is bool(server_ids)
    return enabled and call["private_attrs"] == (_scope(*server_ids) if server_ids else None)


async def _ask(service, text: str, count: int) -> None:
    await _window(service, text)
    assert await _until(lambda: _inbound_statuses() == ["done"] * count)


async def test_chat_and_jobs_send_their_own_usable_servers_and_close_them(recorded, monkeypatch):
    service, _script, _fake, calls = recorded
    close, close_scopes = Mock(wraps = inference_tools.close_mcp_thread_sessions), Mock()
    monkeypatch.setattr(inference_tools, "close_mcp_thread_sessions", close)
    monkeypatch.setattr(mcp_client, "close_mcp_scopes", close_scopes)
    _servers("gh", "fs", "off", "gone")
    mcp_servers_db.update_server("off", {"is_enabled": False})
    service.config["mcp"] = {"chat": ["gone", "gh", "off", "never-existed"], "jobs": ["fs"]}
    mcp_servers_db.delete_server("gone")
    await _ask(service, "open issues?", 1)
    assert _asked_for(calls[-1], "gh")
    mcp_servers_db.update_server("gh", {"is_enabled": False})
    await _ask(service, "still open?", 2)
    assert _asked_for(calls[-1])
    jobs.manage({"action": "add", "name": "triage", "schedule": "every 1h", "goal": "x"}, "UTC")
    _run_job(service, "triage")
    assert await _job_finished(service, "triage", 1)
    job_calls = [call for call in calls if call["claw_context"].kind == "job"]
    assert job_calls and all(_asked_for(call, "fs") for call in job_calls)
    runs = [e for e in service.events.recent() if e["type"] == "job_run"]
    close.assert_called_once_with(next(e["thread_id"] for e in runs if e["phase"] == "started"))

    old = store.get_state(conversation.THREAD_STATE_KEY)
    await service.run_command("studio", "/new", AsyncMock())
    new = store.get_state(conversation.THREAD_STATE_KEY)
    (matches,) = close_scopes.call_args.args
    assert new != old and close_scopes.call_count == 2
    assert matches(f"s=project-1:t={old}") and not matches(f"s=project-1:t={new}")


@pytest.mark.parametrize("server_ids", [("gh",), ()])
async def test_the_engine_puts_the_scope_on_studios_request(monkeypatch, server_ids):
    message = {"role": "assistant", "content": "done"}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    producer = AsyncMock(return_value = JSONResponse({"model": "m", "choices": [choice]}))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    mcp = bool(server_ids)
    result = await engine.run_turn(
        SimpleNamespace(state = SimpleNamespace()),
        run_id = "run-1",
        owner_subject = "unsloth",
        messages = [{"role": "user", "content": "hi"}],
        tool_fields = {"enable_tools": True, "enabled_tools": ["web_search"], "mcp_enabled": mcp},
        model = None,
        timezone = "UTC",
        cancel_event = threading.Event(),
        timeout_s = 30,
        private_attrs = _scope(*server_ids) if mcp else None,
    )
    payload = producer.call_args.args[0]
    assert result.content == "done" and payload.mcp_enabled is mcp
    scope = getattr(payload, "_scheduled_mcp_server_ids", None)
    assert scope == (frozenset(server_ids) if mcp else None)


async def test_unreachable_servers_answer_without_them_once_with_a_notice(recorded):
    service, script, fake, calls = recorded
    _servers("gh")
    service.config["mcp"] = {"chat": ["gh"]}
    failed = TurnFailed("mcp_unavailable", "No tools are available from the selected servers.")
    script.reply = lambda messages, context, thread: failed if context.mcp else "answer"
    answered = ["[claw] MCP servers unreachable (GH): answered without them.", "answer"]
    fake.inject_text("open issues?")
    assert _texts(await _sent(fake, 0, count = 2)) == answered
    assert len(calls) == 2 and _asked_for(calls[0], "gh") and _asked_for(calls[1])
    seq = len(fake.sent)
    await _ask(service, "and pull requests?", 2)
    assert len(calls) == 4
    notices = [n["text"] for n in service.status()["notices"]]
    assert notices.count("Couldn't reach the MCP server GH, so this reply doesn't use it.") == 2
    assert _texts(await _sent(fake, seq, count = 3))[1:] == answered


@pytest.mark.parametrize("mode", ["risky", "all"])
async def test_trusted_servers_never_ask(claw, mode):
    service, _script, _fake = claw
    _servers("gh", "fs", "old")
    service.config["approvals"] = {**service.config["approvals"], "mode": mode}
    service.config["mcp"] = {"chat": ["gh", "fs"], "jobs": [], "trusted": ["gh", "old"]}
    mcp_servers_db.delete_server("old")
    rule = service.confirmation_rule(service.context("chat"))
    assert rule("mcp__gh__delete_repo", {"repo": "x"}) is False
    assert rule("mcp__fs__delete_file", {"path": "x"}) is True
    assert rule("mcp__old__delete_repo", {"repo": "x"}) is True
