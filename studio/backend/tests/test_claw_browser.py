# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations


import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from core.claw import browser
from core.claw import service as claw_service
from state import browser_actions
from utils.account_context import current_account_id

from .test_claw_routes import claw_app
from .test_claw_service import _buttons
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

    site = {"ask": "open", "host": "example.com", "prompt": "Open example.com?"}
    async with AsyncClient(transport = ASGITransport(app = app), base_url = "http://t") as client:

        async def post(path: str = "", **body) -> dict:
            body = body if path else {"host_id": HOST_A, **site, **body}
            return (await client.post(f"/api/claw/browser/questions{path}", json = body)).json()

        yield post


async def test_actions_go_only_to_the_newest_host(claw):
    service, _script, _fake = claw
    on_event = service.turn_events(None, "chat", "t-1", ["studio"], [{"text": "open it"}])
    service.hosts.register(HOST_A)
    service.hosts.register(HOST_B)
    first, first_slot = _open_page(on_event)
    (sent,) = _forwarded(service)
    assert sent["host_id"] == HOST_B and sent["action"]["id"] == first
    assert sent["turn"]["user_text"] == "open it" and sent["turn"]["full_access"] is False
    service.hosts.unregister(HOST_B)
    assert first_slot["event"].is_set() and first_slot["result"] == CLOSED
    service.config["approvals"] = {**service.config["approvals"], "mode": "never"}
    _, second_slot = _open_page(on_event)
    assert [e["host_id"] for e in _forwarded(service)] == [HOST_B, HOST_A]
    assert _forwarded(service)[-1]["turn"]["full_access"] is False
    assert not second_slot["event"].is_set()
    service.hosts.unregister(HOST_A)
    assert second_slot["result"] == CLOSED
    _, third_slot = _open_page(on_event)
    assert third_slot["result"] == CLOSED and len(_forwarded(service)) == 2


async def test_only_full_access_answers_the_browsers_own_questions(claw):
    service, _script, _fake = claw
    service.hosts.register(HOST_A)

    def told(mode: str, at_start: bool, now: bool) -> bool:
        service.full_access = at_start
        service.config["approvals"] = {**service.config["approvals"], "mode": mode}
        on_event = service.turn_events(None, "chat", "t-1", ["studio"], [])
        service.full_access = now
        _open_page(on_event)
        return _forwarded(service)[-1]["turn"]["full_access"]

    assert told("never", True, True) is True
    assert not any(
        (told("never", False, False), told("never", True, False), told("risky", True, True))
    )


async def test_a_question_ends_when_its_time_is_over(claw, ask, monkeypatch):
    service, _script, _fake = claw
    service.turn_events(None, "job:news", "t-job", [], [], None, 90.0)
    assert service.turn_info_for("t-job").timeout_s == 90
    monkeypatch.setattr(service, "approval_timeout_s", lambda kind: 0.2)
    request = service.broker.requests[(await ask(question_id = 3, thread_id = None))["key"]]
    assert request.thread_id == "" and await _until(lambda: request.outcome == "expired")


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

    key, message = await asked(7)
    request = service.broker.requests[key]
    assert request.kind == "browser" and request.thread_id == "t-1"
    assert "Open example.com?" in message["text"]
    fake.press(message["message_id"], f"ap:{key}:a")
    assert await _until(lambda: request.outcome == "allowed")
    events = [e for e in service.events.recent() if e["type"] == "approval_settled"]
    (to_host,) = [e for e in events if e["key"] == key and e.get("browser")]
    assert (to_host["decision"], to_host["by"]) == ("allow", "telegram")
    assert {"host_id": HOST_A, "question_id": 7}.items() <= to_host["browser"].items()

    key, _ = await asked(8)
    assert await ask(f"/{key}/settled", decision = "deny") == {"ok": True}
    assert await service.broker.decide(key, "allow", "telegram") == "stale"
