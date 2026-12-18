# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Browser use for the claw through the open Claw window: offered only while a window hosts it,
actions forwarded to the newest host, ended at once when the window goes, and the panel's gate
questions answerable from Telegram."""

from __future__ import annotations

import asyncio
import time

import pytest
import pytest_asyncio

from core.claw import browser, prompt
from state import browser_actions
from utils.account_context import current_account_id

from .test_claw_service import (  # noqa: F401
    _buttons,
    _inbound_statuses,
    _job_finished,
    _run_job,
    _sent,
    _until,
    _window,
    claw,
    fake,
    recorded,
)

HOST_A = "host-aaaaaaaa"
HOST_B = "host-bbbbbbbb"


def _browser_lines(system: str) -> list[str]:
    return [line for line in system.splitlines() if line.startswith("- Browser:")]


def _action(session: str = "s-claw") -> tuple[str, dict]:
    """A browser action waiting for its tab, as execute_browser_tool registers one."""
    action_id = browser_actions.new_action_id()
    return action_id, browser_actions.begin_browser_action(action_id, session, current_account_id())


def _frame(action_id: str, session: str = "s-claw") -> dict:
    """The tool_output frame Studio's tool loop streams for it."""
    return {
        "type": "tool_output",
        "tool_name": "browser_navigate",
        "tool_call_id": "call_0",
        "text": "",
        "browser_action": {"id": action_id, "session_id": session, "url": "https://example.com"},
    }


def _forwarded(service) -> list[dict]:
    return [e for e in service.events.recent() if e["type"] == "browser_action"]


CLOSED = {"ok": False, "error": browser.WINDOW_CLOSED}


@pytest_asyncio.fixture()
async def api(claw):
    """The claw's routes, served by the running claw of the fixture."""
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from auth.authentication import authenticated_via_api_key, get_current_subject
    from core.claw import service as claw_service
    from routes.claw import router

    service = claw[0]
    app = FastAPI()
    app.include_router(router, prefix = "/api/claw")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    service.app = app
    previous, claw_service._service = claw_service._service, service
    try:
        transport = ASGITransport(app = app)
        async with AsyncClient(transport = transport, base_url = "http://t") as client:
            yield client
    finally:
        claw_service._service = previous


@pytest.mark.asyncio
async def test_browser_tools_are_offered_only_while_a_window_hosts_them(recorded):
    service, script, fake, calls = recorded
    tools = set(browser.CLAW_BROWSER_TOOLS)
    # Wanted, but no window: no tools, and the prompt says why.
    await _window(service, "first")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert not tools & set(calls[-1]["tool_fields"]["enabled_tools"])
    system = calls[-1]["messages"][0]["content"]
    assert _browser_lines(system) == [prompt.BROWSER_LINES["window_closed"]]
    # A window hosts: offered, and the prompt says so.
    service.hosts.register(HOST_A)
    await _window(service, "second")
    assert await _until(lambda: _inbound_statuses() == ["done"] * 2)
    assert tools <= set(calls[-1]["tool_fields"]["enabled_tools"])
    system = calls[-1]["messages"][0]["content"]
    assert _browser_lines(system) == [prompt.BROWSER_LINES["available"]]
    # Turned off by the owner: neither, window or not.
    service.config["browser"] = {"chat": False, "jobs": False}
    await _window(service, "third")
    assert await _until(lambda: _inbound_statuses() == ["done"] * 3)
    assert not tools & set(calls[-1]["tool_fields"]["enabled_tools"])
    assert _browser_lines(calls[-1]["messages"][0]["content"]) == []
    # Jobs have their own switch.
    from core.claw import jobs

    service.config["browser"] = {"chat": False, "jobs": True}
    jobs.manage({"action": "add", "name": "look", "schedule": "every 1h", "goal": "x"}, "UTC")
    _run_job(service, "look")
    assert await _job_finished(service, "look", 1)
    job = next(call for call in calls if call["claw_context"].kind == "job")
    assert tools <= set(job["tool_fields"]["enabled_tools"])
    assert _browser_lines(job["messages"][0]["content"]) == [prompt.BROWSER_LINES["available"]]
    service.hosts.unregister(HOST_A)


@pytest.mark.asyncio
async def test_actions_go_only_to_the_newest_host(claw):
    service, script, fake = claw
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "open it"}])
    service.hosts.register(HOST_A)
    service.hosts.register(HOST_B)
    first, first_slot = _action()
    on_event(_frame(first))
    forwarded = _forwarded(service)
    assert [e["host_id"] for e in forwarded] == [HOST_B]
    assert forwarded[0]["action"]["id"] == first
    assert forwarded[0]["turn"] == {
        "run_key": "t-1",
        "thread_id": "t-1",
        "kind": "chat",
        "user_text": "open it",
        "full_access": False,
    }
    # A renewal does not make the older window the host.
    service.hosts.register(HOST_A)
    assert service.hosts.live() == HOST_A
    service.hosts.register(HOST_B)
    assert service.hosts.live() == HOST_B
    # The newest window closes: what it held ends at once, the next action goes to the other.
    service.hosts.unregister(HOST_B)
    assert first_slot["event"].is_set() and first_slot["result"] == CLOSED
    second, second_slot = _action()
    on_event(_frame(second))
    assert [e["host_id"] for e in _forwarded(service)] == [HOST_B, HOST_A]
    assert not second_slot["event"].is_set()
    # No window at all: the action ends at once, forwarded nowhere.
    service.hosts.unregister(HOST_A)
    assert second_slot["result"] == CLOSED
    third, third_slot = _action()
    on_event(_frame(third))
    assert third_slot["result"] == CLOSED
    assert len(_forwarded(service)) == 2


@pytest.mark.asyncio
async def test_ask_before_nothing_gives_the_browser_full_access(claw):
    """ "Ask before: Nothing" lets the panel's gate ask nothing, as Chat's Full Access."""
    service, script, fake = claw
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "open it"}])
    service.hosts.register(HOST_A)
    service.config["approvals"] = {**service.config["approvals"], "mode": "never"}
    on_event(_frame(_action()[0]))
    assert _forwarded(service)[-1]["turn"]["full_access"] is True
    service.hosts.unregister(HOST_A)


@pytest.mark.asyncio
async def test_a_lapsed_lease_ends_the_browser_tool_at_once(claw, monkeypatch):
    """A window that vanished without unregistering: its lease lapses and the tool waiting on
    it returns the window-closed error then, not after its own two-minute timeout."""
    from core.inference.browser_agent import execute_browser_tool

    service, script, fake = claw
    monkeypatch.setattr(browser, "LEASE_S", 0.4)
    monkeypatch.setattr(browser, "WATCH_S", 0.05)
    loop = asyncio.get_running_loop()
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [])
    assert service.hosts.register(HOST_A) == {"lease_s": 0}

    def output(item: dict) -> None:
        frame = {**item, "type": "tool_output", "tool_name": "browser_snapshot"}
        loop.call_soon_threadsafe(on_event, {**frame, "tool_call_id": "call_0", "text": ""})

    started = time.monotonic()
    result = await asyncio.to_thread(
        execute_browser_tool,
        "browser_snapshot",
        {},
        output_callback = output,
        session_id = "s-claw",
        timeout = 120,
    )
    assert result == f"Error: {browser.WINDOW_CLOSED}"
    assert time.monotonic() - started < 3
    assert [e["host_id"] for e in _forwarded(service)] == [HOST_A]
    assert service.hosts.live() is None


@pytest.mark.asyncio
async def test_a_job_run_that_ends_withdraws_its_open_browser_question(claw):
    """A job out of time while its browser question waits: the question is withdrawn, so a late
    Allow runs nothing, and the window hears which run ended."""
    from core.claw import jobs
    from core.claw.engine import TurnFailed

    service, script, fake = claw
    jobs.manage({"action": "add", "name": "probe", "schedule": "every 2h", "goal": "x"}, "UTC")
    opened = []

    def reply(messages, context, thread):
        question = {"host_id": HOST_A, "question_id": 3, "ask": "open", "host": "example.com"}
        opened.append(service.broker.open_browser(question, service.turn_info_for(thread)))
        return TurnFailed("timeout", "out of time")

    script.reply = reply
    _run_job(service, "probe")
    finished = await _job_finished(service, "probe", 1)
    assert finished and finished[-1]["status"] == "failed"
    (request,) = opened
    assert await _until(lambda: request.outcome == "cancelled")
    assert finished[-1]["thread_id"] == request.thread_id
    assert await service.broker.decide(request.key, "allow", "studio") == "stale"


@pytest.mark.asyncio
async def test_a_refusing_run_denies_browser_questions_without_asking(claw, api):
    """The heartbeat refuses what needs approval by default: its browser questions too."""
    service, script, fake = claw
    service.turn_events(None, "heartbeat", "t-hb", [], [])
    question = {
        "host_id": HOST_A,
        "question_id": 9,
        "ask": "open",
        "host": "example.com",
        "prompt": "Open example.com?",
        "thread_id": "t-hb",
    }
    answer = await api.post("/api/claw/browser/questions", json = question)
    assert answer.json() == {"key": None, "decision": "deny"}
    assert service.broker.pending() == []


@pytest.mark.asyncio
async def test_gate_questions_are_broker_requests_settled_from_telegram(claw, api):
    service, script, fake = claw
    service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "book it"}])
    question = {
        "host_id": HOST_A,
        "question_id": 7,
        "ask": "open",
        "host": "example.com",
        "prompt": "Open example.com?",
        "thread_id": "t-1",
    }
    answer = await api.post("/api/claw/browser/questions", json = question)
    key = answer.json()["key"]
    request = service.broker.requests[key]
    assert request.kind == "browser" and request.thread_id == "t-1"
    out = await _sent(fake, 0, predicate = lambda o: any(_buttons(m) for m in o))
    prompt_message = next(m for m in out if _buttons(m))
    assert "browser: Open example.com?" in prompt_message["text"]
    assert _buttons(prompt_message) == ["Allow", "Deny"]
    fake.press(prompt_message["message_id"], f"ap:{key}:a")
    assert await _until(lambda: request.outcome == "allowed")
    # The host hears the decision and answers its panel's question.
    to_host = [
        e
        for e in service.events.recent()
        if e["type"] == "approval_settled" and e["key"] == key and e.get("browser")
    ]
    assert len(to_host) == 1
    assert to_host[0]["decision"] == "allow" and to_host[0]["by"] == "telegram"
    assert to_host[0]["browser"]["host_id"] == HOST_A
    assert to_host[0]["browser"]["question_id"] == 7
    edits = await _sent(
        fake,
        0,
        predicate = lambda o: any(
            m.get("edited_message_id") == prompt_message["message_id"] for m in o
        ),
    )
    edit = next(m for m in edits if m.get("edited_message_id") == prompt_message["message_id"])
    assert edit["text"].startswith("Allowed on Telegram")

    # A question answered in the panel: the Telegram prompt says so, and a late press is stale.
    seq = len(fake.sent)
    second = await api.post("/api/claw/browser/questions", json = {**question, "question_id": 8})
    key2 = second.json()["key"]
    out = await _sent(fake, seq, predicate = lambda o: any(_buttons(m) for m in o))
    prompt2 = next(m for m in out if _buttons(m))
    settled = await api.post(
        f"/api/claw/browser/questions/{key2}/settled", json = {"decision": "deny"}
    )
    assert settled.json() == {"ok": True}
    edits = await _sent(
        fake,
        seq,
        predicate = lambda o: any(m.get("edited_message_id") == prompt2["message_id"] for m in o),
    )
    edit2 = next(m for m in edits if m.get("edited_message_id") == prompt2["message_id"])
    assert edit2["text"].startswith("Denied in Studio")
    assert await service.broker.decide(key2, "allow", "telegram") == "stale"


def test_the_claw_offers_only_studios_browser_tools():
    from core.inference.tools import BROWSER_TOOL_NAMES
    assert browser.CLAW_BROWSER_TOOLS
    assert set(browser.CLAW_BROWSER_TOOLS) <= set(BROWSER_TOOL_NAMES)
