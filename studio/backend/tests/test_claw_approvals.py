# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw approvals: the claw's own confirmation rule, how long its turns wait for an answer, and
the broker that routes each request to the Claw window and Telegram."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid

import anyio
import pytest

from core.claw import approvals, engine, store, workspace
from core.claw.channels.base import Inbound
from core.claw.engine import TurnFailed
from core.inference import studio_tool_loop as loop_mod
from state import tool_approvals, tool_policy

from ._fake_telegram_api import OWNER_ID, STRANGER_ID
from .test_claw_service import Script, _job_finished, _run_job, _sent, claw, fake  # noqa: F401
from .test_studio_tool_loop import (  # noqa: F401
    _DONE,
    FakeTransport,
    _events,
    _run,
    _sse,
    _tool,
    executed,
)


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


# The claw's rule, row by row (FINAL.md 2.12). Each row: call, arguments, full access, then what
# "risky", "all" and "never" answer. None leaves the call to Studio's off-mode rule.
_HIGH_RISK_SHELL = {"command": "sudo rm -rf /etc"}
_HIGH_RISK_PYTHON = {"code": "import shutil; shutil.rmtree('/home')"}
_RULE_ROWS = [
    ("send_file", {"path": "out/a.txt"}, False, False, False, False),
    ("job", {"action": "list"}, False, False, False, False),
    ("job_done", {"notify": False}, False, False, False, False),
    ("heartbeat", {"action": "list"}, False, False, False, False),
    ("claw_status", {}, False, False, False, False),
    ("search_conversation", {"query": "invoice"}, False, False, False, False),
    ("view_image", {"path": "inbox/a.png"}, False, False, False, False),
    ("read_skill", {"name": "pdf"}, False, False, False, False),
    ("background_task", {"action": "list"}, False, False, False, False),
    ("web_search", {"query": "weather"}, False, False, False, False),
    ("web_search", {"url": "https://example.com"}, False, False, True, False),
    ("edit_file", {"path": "notes.md"}, False, False, True, False),
    ("edit_file", {"path": "/etc/hosts"}, False, False, True, False),
    ("edit_file", {"path": "notes.md"}, True, False, True, False),
    ("edit_file", {"path": "/etc/hosts"}, True, True, True, False),
    ("terminal", _HIGH_RISK_SHELL, False, None, True, False),
    ("python", {"code": "print(1)"}, False, None, True, False),
    ("terminal", {"command": "ls -la"}, True, False, True, False),
    ("terminal", _HIGH_RISK_SHELL, True, True, True, False),
    ("python", {"code": "print(1)"}, True, False, True, False),
    ("python", _HIGH_RISK_PYTHON, True, True, True, False),
    ("mcp__gh__get_issue", {"number": 1}, False, False, True, False),
    ("mcp__gh__delete_repo", {"repo": "x"}, False, True, True, False),
    ("mcp__trusted__delete_repo", {"repo": "x"}, False, False, False, False),
    ("browser_navigate", {"url": "https://example.com"}, False, False, False, False),
    ("browser_click", {"ref": "e1"}, False, False, False, False),
    ("render_html", {"code": "<p>hi</p>"}, False, True, True, False),
    ("some_new_tool", {}, True, True, True, False),
]


@pytest.mark.parametrize("mode", ["risky", "all", "never"])
@pytest.mark.parametrize(
    "name, arguments, full_access, risky, every, never",
    _RULE_ROWS,
    ids = [
        f"{row[0]}-{'full' if row[2] else 'sandbox'}-{index}"
        for index, row in enumerate(_RULE_ROWS)
    ],
)
def test_the_claw_rule_table(tmp_path, mode, name, arguments, full_access, risky, every, never):
    rule = approvals.claw_confirmation_rule(
        mode, full_access, str(tmp_path), trusted_prefixes = ("mcp__trusted__",)
    )
    want = {"risky": risky, "all": every, "never": never}[mode]
    assert rule(name, dict(arguments)) is want


class Gated:
    """Stands in for engine.run_turn with Studio's approval gate in front of one tool call: the
    call parks on a real decision slot, announced with the frames Studio's tool loop sends, and
    the turn goes on (through the script) once the slot is answered, refused or expired."""

    def __init__(
        self,
        script: Script,
        tool: str = "terminal",
        arguments = None,
        host_access: bool = False,
        gated: int = 1,
    ) -> None:
        self.script = script
        self.tool = tool
        self.arguments = arguments or {"command": "rm -rf out/old-builds"}
        self.host_access = host_access
        self.gated = gated
        self.results: list[str] = []
        # The approval wait and refusal each call's cancel event carried.
        self.waits: list[tuple] = []
        self.approval_ids: list[str] = []

    async def __call__(self, app, **kwargs):
        cancel = kwargs["cancel_event"]
        self.waits.append(
            (getattr(cancel, "approval_timeout_s", None), getattr(cancel, "approval_refuse", None))
        )
        if self.gated > 0:
            self.gated -= 1
            self.results.append(await self._call(cancel, kwargs["on_event"], kwargs))
            if cancel.is_set():
                raise TurnFailed("cancelled")
        return await self.script(app, **kwargs)

    async def _call(self, cancel, on_event, kwargs) -> str:
        session = (kwargs.get("extra_fields") or {}).get("session_id") or ""
        approval_id = tool_approvals.new_approval_id()
        self.approval_ids.append(approval_id)
        slot = tool_approvals.begin_tool_decision(session, approval_id)
        if self.host_access:
            slot["host_access"] = True
        call_id = f"call_{len(self.results)}"
        frame = {"tool_name": self.tool, "tool_call_id": call_id}
        on_event(
            {
                "type": "tool_start",
                **frame,
                "arguments": self.arguments,
                "approval_id": approval_id,
                "awaiting_confirmation": True,
            }
        )
        verdict = await asyncio.to_thread(
            tool_approvals.wait_tool_decision, slot, approval_id, cancel
        )
        if verdict == "deny":
            result = tool_approvals.denied_tool_message(tool_approvals.decision_reason(slot))
        else:
            on_event({"type": "tool_approved", **frame, "approval_id": approval_id})
            result = "removed 3 folders"
        on_event({"type": "tool_end", **frame, "result": result})
        return result


def _buttons(message: dict) -> list[str]:
    markup = message.get("reply_markup") or {}
    return [button["text"] for row in markup.get("inline_keyboard") or [] for button in row]


def _press_data(message: dict, label: str) -> str:
    markup = message.get("reply_markup") or {}
    return next(
        button["callback_data"]
        for row in markup["inline_keyboard"]
        for button in row
        if button["text"] == label
    )


async def _prompt(
    fake,
    seq: int = 0,
    timeout: float = 10.0,
) -> dict:
    """The next approval prompt the bot sent (a message with buttons)."""

    def asked(out: list[dict]) -> bool:
        return any(_buttons(m) for m in out)

    out = await _sent(fake, seq, timeout = timeout, predicate = asked)
    prompts = [m for m in out if m["method"] == "sendMessage" and _buttons(m)]
    assert prompts, "no approval prompt reached Telegram"
    return prompts[0]


async def _edit_of(
    fake,
    message_id: int,
    timeout: float = 10.0,
) -> dict:
    out = await _sent(
        fake,
        0,
        timeout = timeout,
        predicate = lambda o: any(m.get("edited_message_id") == message_id for m in o),
    )
    edits = [m for m in out if m.get("edited_message_id") == message_id]
    assert edits, f"the prompt {message_id} was never edited"
    return edits[-1]


async def _until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


def _window(service, text: str):
    return service.receive(
        Inbound(
            channel = "studio",
            key = f"studio:{uuid.uuid4()}",
            text = text,
            sent_at = store.now_ms(),
        )
    )


def _pending_key(service) -> str:
    pending = service.broker.pending()
    assert len(pending) == 1
    return pending[0].key


def _inbound_statuses() -> list[str]:
    with store.connect() as conn:
        return [r["status"] for r in conn.execute("SELECT status FROM claw_inbound")]


@pytest.fixture()
def gated(claw, monkeypatch):
    service, script, fake = claw
    gate = Gated(script)
    monkeypatch.setattr(engine, "run_turn", gate)
    return service, gate, fake


@pytest.mark.asyncio
async def test_a_window_allow_resolves_and_edits_the_telegram_prompt(gated):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from auth.authentication import authenticated_via_api_key, get_current_subject
    from core.claw import service as claw_service
    from routes.claw import router as claw_router

    service, gate, fake = gated
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    assert prompt["text"].startswith("Approve this action?")
    assert "terminal: rm -rf out/old-builds" in prompt["text"]
    assert _buttons(prompt) == ["Allow", "Deny"]
    key = _pending_key(service)

    app = FastAPI()
    app.include_router(claw_router, prefix = "/api/claw")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    service.app = app
    claw_service._service, previous = service, claw_service._service
    try:
        async with AsyncClient(transport = ASGITransport(app = app), base_url = "http://t") as api:
            listed = (await api.get("/api/claw/approvals")).json()["approvals"]
            assert [item["key"] for item in listed] == [key]
            answer = await api.post(f"/api/claw/approvals/{key}", json = {"decision": "allow"})
            assert answer.json() == {"result": "done"}
            again = await api.post(f"/api/claw/approvals/{key}", json = {"decision": "allow"})
            assert again.json() == {"result": "stale"}
    finally:
        claw_service._service = previous
    edit = await _edit_of(fake, prompt["message_id"])
    assert edit["text"].startswith("Allowed in Studio")
    assert edit["reply_markup"] == {"inline_keyboard": []}
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == ["removed 3 folders"]
    assert service.broker.requests[key].outcome == "allowed"
    assert service.broker.requests[key].by == "studio"


@pytest.mark.asyncio
async def test_a_telegram_allow_resolves_and_the_window_learns_it(gated):
    service, gate, fake = gated
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    key = _pending_key(service)
    asked = [e for e in service.events.recent() if e["type"] == "approval"]
    assert [e["approval"]["key"] for e in asked] == [key]
    fake.press(prompt["message_id"], _press_data(prompt, "Allow"))
    edit = await _edit_of(fake, prompt["message_id"])
    assert edit["text"].startswith("Allowed on Telegram")
    acks = [m for m in fake.sent if m["method"] == "answerCallbackQuery"]
    assert [m["text"] for m in acks] == ["Allowed"]
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == ["removed 3 folders"]
    settled = [
        e for e in service.events.recent() if e["type"] == "approval_settled" and e["key"] == key
    ]
    assert settled and settled[-1]["outcome"] == "allowed" and settled[-1]["by"] == "telegram"


@pytest.mark.asyncio
async def test_a_strangers_button_press_is_ignored(gated):
    service, gate, fake = gated
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    key = _pending_key(service)
    data = _press_data(prompt, "Allow")
    fake.press(prompt["message_id"], data, from_id = STRANGER_ID)
    # In the owner's chat too: the sender decides, not the chat.
    fake.press(prompt["message_id"], data, from_id = STRANGER_ID, chat_id = OWNER_ID)
    assert await _until(lambda: sum(e["type"] == "ignored" for e in service.events.recent()) == 2)
    request = service.broker.requests[key]
    assert request.outcome is None and request.answering is None
    assert tool_approvals.tool_decision_is_pending(gate.approval_ids[0])
    assert not [m for m in fake.sent if m.get("edited_message_id") == prompt["message_id"]]
    assert await service.broker.decide(key, "deny", "studio") == "done"
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == [tool_approvals.TOOL_REJECTED_MESSAGE]


@pytest.mark.asyncio
async def test_a_deny_after_an_allow_is_stale(gated):
    service, gate, fake = gated
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    key = _pending_key(service)
    fake.press(prompt["message_id"], _press_data(prompt, "Allow"))
    assert await _until(lambda: service.broker.requests[key].outcome is not None)
    assert await service.broker.decide(key, "deny", "studio") == "stale"
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == ["removed 3 folders"]
    assert service.broker.requests[key].by == "telegram"


@pytest.mark.asyncio
async def test_a_late_deny_does_not_take_over_who_allowed(claw, monkeypatch):
    """Between the answer and the run's confirming frame a second answer is stale, and it must
    not change who the outcome names."""
    service, script, fake = claw
    monkeypatch.setattr(workspace, "session_id", lambda: "s-claw")
    turn = approvals.TurnInfo(
        origin = "chat",
        thread_id = "t-1",
        run_id = None,
        origins = ["studio"],
        timeout_s = 60,
        refuse = False,
    )
    slot = tool_approvals.begin_tool_decision("s-claw", "ap-late")
    start = {
        "type": "tool_start",
        "tool_name": "terminal",
        "tool_call_id": "c1",
        "arguments": {"command": "make clean"},
        "approval_id": "ap-late",
        "awaiting_confirmation": True,
    }
    service.broker.on_frame(start, turn)
    key = _pending_key(service)
    assert await service.broker.decide(key, "allow", "telegram") == "done"
    assert await service.broker.decide(key, "deny", "studio") == "stale"
    assert slot["decision"] == "allow"
    service.broker.on_frame({"type": "tool_approved", "tool_call_id": "c1"}, turn)
    assert await _until(lambda: service.broker.requests[key].outcome == "allowed")
    assert service.broker.requests[key].by == "telegram"
    tool_approvals.abort_tool_decision(slot, "ap-late")


@pytest.mark.asyncio
async def test_a_host_access_call_cannot_be_allowed_from_telegram(gated):
    service, gate, fake = gated
    gate.host_access = True
    fake.inject_text("tidy my home folder")
    prompt = await _prompt(fake)
    assert _buttons(prompt) == ["Deny"]
    assert "Decide in Unsloth Studio" in prompt["text"]
    key = _pending_key(service)
    # A forged Allow press (the button is not there) is refused.
    fake.press(prompt["message_id"], f"ap:{key}:a")
    assert await _until(lambda: any(m["method"] == "answerCallbackQuery" for m in fake.sent))
    ack = next(m for m in fake.sent if m["method"] == "answerCallbackQuery")
    assert ack["text"] == "Decide in Unsloth Studio"
    assert service.broker.requests[key].outcome is None
    assert tool_approvals.tool_decision_is_pending(gate.approval_ids[0])
    assert await service.broker.decide(key, "allow", "telegram") == "studio_only"
    assert await service.broker.decide(key, "allow", "studio") == "done"
    edit = await _edit_of(fake, prompt["message_id"])
    assert edit["text"].startswith("Allowed in Studio")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == ["removed 3 folders"]


@pytest.mark.asyncio
async def test_an_unanswered_approval_expires_with_the_expired_message(gated, monkeypatch):
    service, gate, fake = gated
    monkeypatch.setattr(service, "approval_timeout_s", lambda kind: 1.0)
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    key = _pending_key(service)
    edit = await _edit_of(fake, prompt["message_id"])
    assert edit["text"].startswith("Expired: nobody answered in time")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.results == [tool_approvals.TOOL_APPROVAL_EXPIRED_MESSAGE]
    assert service.broker.requests[key].outcome == "expired"
    assert gate.waits[0] == (1.0, False)
    # The turn went on: the model read the expiry as the call's result and answered.
    out = await _sent(fake, 0, predicate = lambda o: any(m.get("text") == "ok" for m in o))
    assert any(m.get("text") == "ok" for m in out)


@pytest.mark.asyncio
async def test_stop_cancels_a_pending_approval(gated):
    service, gate, fake = gated
    fake.inject_text("clean up the old builds")
    prompt = await _prompt(fake)
    key = _pending_key(service)
    fake.inject_text("/stop")
    edit = await _edit_of(fake, prompt["message_id"])
    assert edit["text"].startswith("Cancelled")
    assert service.broker.requests[key].outcome == "cancelled"
    out = await _sent(
        fake, 0, predicate = lambda o: any(m.get("text") == "[claw] Stopped." for m in o)
    )
    assert any(m.get("text") == "[claw] Stopped." for m in out)
    assert not tool_approvals.tool_decision_is_pending(gate.approval_ids[0])
    assert gate.results == [tool_approvals.TOOL_REJECTED_MESSAGE]
    assert await _until(lambda: _inbound_statuses() == ["done"])
    # A press on the cancelled prompt now changes nothing.
    assert await service.broker.decide(key, "allow", "telegram") == "stale"


@pytest.mark.asyncio
async def test_a_job_that_asks_waits_at_most_its_time_left(gated):
    service, gate, fake = gated
    from core.claw import jobs

    jobs.manage(
        {"action": "add", "name": "quick", "schedule": "every 2h", "goal": "x", "max_minutes": 1},
        "UTC",
    )
    _run_job(service, "quick")
    prompt = await _prompt(fake)
    # Jobs reach Telegram whether or not the window is open.
    assert "Job: quick" in prompt["text"]
    timeout_s, refuse = gate.waits[0]
    assert refuse is False
    assert 55 <= timeout_s <= 60  # the 30 minute approval wait, cut to the run's minute
    fake.press(prompt["message_id"], _press_data(prompt, "Allow"))
    finished = await _job_finished(service, "quick", 1)
    assert finished and finished[-1]["status"] == "succeeded"
    assert gate.results == ["removed 3 folders"]
    # The nudge waits on what was left after that.
    assert len(gate.waits) == 2 and gate.waits[1][0] <= timeout_s


@pytest.mark.asyncio
async def test_a_heartbeat_that_denies_gets_the_refused_message(gated):
    service, gate, fake = gated
    replies: list[str] = []

    async def reply(line, markdown = False):
        replies.append(line)

    await service.run_command("studio", "/heartbeat on", reply)
    workspace.heartbeat_add("Check the render")
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    finished = await _job_finished(service, "heartbeat", 1)
    assert finished
    assert gate.results == [tool_approvals.TOOL_REFUSED_MESSAGE]
    assert gate.waits[0][1] is True
    assert service.broker.requests == {}
    assert not any(_buttons(m) for m in fake.sent_after(seq))


@pytest.mark.asyncio
async def test_a_window_turn_asks_telegram_only_when_nobody_watches_the_window(gated):
    service, gate, fake = gated
    viewer = service.events.subscribe()  # a Studio tab follows the claw's events
    try:
        await _window(service, "clean up the old builds")
        assert await _until(lambda: len(service.broker.pending()) == 1)
        key = _pending_key(service)
        await asyncio.sleep(0.3)
        assert not any(_buttons(m) for m in fake.sent)
        assert service.broker.requests[key].asked == ["studio"]
        assert await service.broker.decide(key, "allow", "studio") == "done"
        assert await _until(lambda: _inbound_statuses() == ["done"])
    finally:
        service.events.unsubscribe(viewer)
    # The tab closed a moment ago: the owner is still taken to be at the window.
    assert service.events.viewer_seen_within(approvals.VIEWER_GRACE_S)
    # Nobody has watched for longer than the grace: the phone is asked too.
    service.events._viewer_seen = time.monotonic() - approvals.VIEWER_GRACE_S - 1
    gate.gated = 1
    seq = len(fake.sent)
    await _window(service, "and the logs")
    prompt = await _prompt(fake, seq)
    assert _buttons(prompt) == ["Allow", "Deny"]
    fake.press(prompt["message_id"], _press_data(prompt, "Allow"))
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert gate.results == ["removed 3 folders", "removed 3 folders"]
    # The window-only turns sent no reply to Telegram, only the prompt.
    sent = [m for m in fake.sent if m["method"] == "sendMessage"]
    assert [m["message_id"] for m in sent] == [prompt["message_id"]]
