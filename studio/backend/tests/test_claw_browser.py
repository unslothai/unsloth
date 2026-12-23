# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from core.claw import browser, jobs, prompt
from core.claw import service as claw_service
from core.claw.engine import TurnFailed
from core.inference.browser_agent import execute_browser_tool
from state import browser_actions
from utils.account_context import current_account_id

from .test_claw_routes import claw_app
from .test_claw_service import _buttons, _inbound_statuses, _job_finished, _run_job
from .test_claw_service import _sent, _until, _window, claw, fake, recorded  # noqa: F401

pytestmark = pytest.mark.asyncio

HOST_A = "host-aaaaaaaa"
HOST_B = "host-bbbbbbbb"
CLOSED = {"ok": False, "error": browser.WINDOW_CLOSED}


def _open_page(on_event) -> tuple[str, dict]:
    action_id = browser_actions.new_action_id()
    slot = browser_actions.begin_browser_action(action_id, "s-claw", current_account_id())
    action = {"id": action_id, "session_id": "s-claw", "url": "https://example.com"}
    frame = {"type": "tool_output", "tool_name": "browser_navigate", "tool_call_id": "call_0"}
    on_event({**frame, "text": "", "browser_action": action})
    return action_id, slot


def _forwarded(service) -> list[dict]:
    return [e for e in service.events.recent() if e["type"] == "browser_action"]


@pytest_asyncio.fixture()
async def ask(claw, monkeypatch):
    app = claw[0].app = claw_app()
    monkeypatch.setattr(claw_service, "_service", claw[0])

    async with AsyncClient(transport = ASGITransport(app = app), base_url = "http://t") as client:

        async def post(path: str = "", **body) -> dict:
            if not path:
                site = {"ask": "open", "host": "example.com", "prompt": "Open example.com?"}
                body = {"host_id": HOST_A, **site, **body}
            return (await client.post(f"/api/claw/browser/questions{path}", json = body)).json()

        yield post


async def test_the_prompt_and_tools_follow_the_settings_not_the_window(recorded):
    service, _script, _fake, calls = recorded
    tools = set(browser.CLAW_BROWSER_TOOLS)

    def prefix(call: dict) -> tuple[str, list[str]]:
        return call["messages"][0]["content"], call["tool_fields"]["enabled_tools"]

    def has_browser(prefix: tuple[str, list[str]]) -> bool:
        system, enabled = prefix
        lines = [line for line in system.splitlines() if line.startswith("- Browser:")]
        assert lines in ([], [prompt.BROWSER_LINE])
        assert tools & set(enabled) == (tools if lines else set())
        return bool(lines)

    async def turn(count: int) -> tuple[str, list[str]]:
        await _window(service, "hi")
        assert await _until(lambda: _inbound_statuses() == ["done"] * count)
        return prefix(calls[-1])

    without = await turn(1)
    assert has_browser(without)
    service.hosts.register(HOST_A)
    assert await turn(2) == without
    service.hosts.unregister(HOST_A)
    assert await turn(3) == without

    service.config["browser"] = {"chat": False, "jobs": True}
    assert not has_browser(await turn(4))
    jobs.manage({"action": "add", "name": "look", "schedule": "every 1h", "goal": "x"}, "UTC")
    _run_job(service, "look")
    assert await _job_finished(service, "look", 1)
    assert has_browser(prefix(next(c for c in calls if c["claw_context"].kind == "job")))


async def test_actions_go_only_to_the_newest_host(claw):
    service, _script, _fake = claw
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "open it"}])
    service.hosts.register(HOST_A)
    service.hosts.register(HOST_B)
    first, first_slot = _open_page(on_event)
    (sent,) = _forwarded(service)
    assert sent["host_id"] == HOST_B and sent["action"]["id"] == first
    turn = {"run_key": "t-1", "thread_id": "t-1", "kind": "chat", "user_text": "open it"}
    assert sent["turn"] == {**turn, "full_access": False}
    for host in (HOST_A, HOST_B):
        service.hosts.register(host)
        assert service.hosts.live() == host

    service.hosts.unregister(HOST_B)
    assert first_slot["event"].is_set() and first_slot["result"] == CLOSED
    service.config["approvals"] = {**service.config["approvals"], "mode": "never"}
    _, second_slot = _open_page(on_event)
    assert [e["host_id"] for e in _forwarded(service)] == [HOST_B, HOST_A]
    assert _forwarded(service)[-1]["turn"]["full_access"] is True
    assert not second_slot["event"].is_set()
    service.hosts.unregister(HOST_A)
    assert second_slot["result"] == CLOSED
    _, third_slot = _open_page(on_event)
    assert third_slot["result"] == CLOSED and len(_forwarded(service)) == 2


async def test_a_lapsed_lease_ends_the_browser_tool_at_once(claw, monkeypatch):
    service, _script, _fake = claw
    monkeypatch.setattr(browser, "LEASE_S", 0.4)
    monkeypatch.setattr(browser, "WATCH_S", 0.05)
    loop = asyncio.get_running_loop()
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [])
    service.hosts.register(HOST_A)

    def output(item: dict) -> None:
        frame = {**item, "type": "tool_output", "tool_name": "browser_snapshot"}
        loop.call_soon_threadsafe(on_event, {**frame, "tool_call_id": "call_0", "text": ""})

    options = {"output_callback": output, "session_id": "s-claw", "timeout": 120}
    running = asyncio.to_thread(execute_browser_tool, "browser_snapshot", {}, **options)
    result = await asyncio.wait_for(running, timeout = 3)
    assert result == f"Error: {browser.WINDOW_CLOSED}"
    assert [e["host_id"] for e in _forwarded(service)] == [HOST_A]
    assert service.hosts.live() is None


async def test_gate_questions_are_settled_from_telegram_or_the_window(claw, ask):
    service, _script, fake = claw
    service.turn_events(None, "heartbeat", "t-hb", [], [])
    refused = await ask(question_id = 9, thread_id = "t-hb")
    assert refused == {"key": None, "decision": "deny"} and service.broker.pending() == []

    service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "book it"}])

    async def asked(question_id: int) -> tuple[str, dict]:
        seq = len(fake.sent)
        key = (await ask(question_id = question_id, thread_id = "t-1"))["key"]
        out = await _sent(fake, seq, predicate = lambda o: any(_buttons(m) for m in o))
        return key, next(m for m in out if _buttons(m))

    async def edited(message: dict) -> str:
        def edits(out):
            return [m for m in out if m.get("edited_message_id") == message["message_id"]]

        return edits(await _sent(fake, 0, predicate = edits))[0]["text"]

    key, message = await asked(7)
    request = service.broker.requests[key]
    assert request.kind == "browser" and request.thread_id == "t-1"
    assert "browser: Open example.com?" in message["text"]
    assert _buttons(message) == ["Allow", "Deny"]
    fake.press(message["message_id"], f"ap:{key}:a")
    assert await _until(lambda: request.outcome == "allowed")
    events = [e for e in service.events.recent() if e["type"] == "approval_settled"]
    (to_host,) = [e for e in events if e["key"] == key and e.get("browser")]
    assert (to_host["decision"], to_host["by"]) == ("allow", "telegram")
    assert {"host_id": HOST_A, "question_id": 7}.items() <= to_host["browser"].items()
    assert (await edited(message)).startswith("Allowed on Telegram")

    key, message = await asked(8)
    assert await ask(f"/{key}/settled", decision = "deny") == {"ok": True}
    assert (await edited(message)).startswith("Denied in Unsloth")
    assert await service.broker.decide(key, "allow", "telegram") == "stale"


async def test_a_finished_job_withdraws_its_open_browser_question(claw):
    service, script, _fake = claw
    opened = []

    def reply(messages, context, thread):
        question = {"host_id": HOST_A, "question_id": 3, "ask": "open", "host": "example.com"}
        opened.append(service.broker.open_browser(question, service.turn_info_for(thread)))
        return TurnFailed("timeout", "out of time")

    script.reply = reply
    jobs.manage({"action": "add", "name": "probe", "schedule": "every 2h", "goal": "x"}, "UTC")
    _run_job(service, "probe")
    (finished,) = await _job_finished(service, "probe", 1)
    (request,) = opened
    assert finished["thread_id"] == request.thread_id
    assert await _until(lambda: request.outcome == "cancelled", 2)
    assert await service.broker.decide(request.key, "allow", "studio") == "stale"
