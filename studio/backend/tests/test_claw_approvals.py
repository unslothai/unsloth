# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

import anyio
import pytest
from fastapi.responses import StreamingResponse

from core.claw import approvals, engine, store, tools, workspace
from core.claw.engine import TurnFailed
from core.inference import os_sandbox
from core.inference import tools as studio_tools
from core.inference.llama_keepwarm import unattended_activity
from routes import inference as inference_routes
from state import tool_approvals, tool_policy

from ._fake_telegram_api import OWNER_ID, STRANGER_ID
from .test_claw_service import (  # noqa: F401
    _add_job,
    _buttons,
    _inbound_statuses,
    _run_job,
    _sent,
    _texts,
    _until,
    claw,
    fake,
)


@contextlib.contextmanager
def _override(rule):
    token = tool_policy.confirmation_override.set(rule)
    try:
        yield
    finally:
        tool_policy.confirmation_override.reset(token)


def _ask(name, **policy):
    fields = {
        "confirm_tool_calls": True,
        "bypass_permissions": False,
        "permission_mode": "off",
        "arguments": {},
        "is_high_risk": lambda n, a: False,
        "never_needs": lambda n: False,
    }
    return tool_policy.needs_tool_confirmation(name = name, **{**fields, **policy})


def test_the_override_decides_before_the_studio_rules_in_tool_threads_too():
    def answers():
        mcp = "mcp__x__y"
        overridden = [_ask(mcp), _ask(mcp, bypass_permissions = True), _ask("edit_file", **ask)]
        off = _ask(mcp, confirm_tool_calls = False)
        return [*overridden, off, _ask("web_search", **ask), _ask("web_search")]

    async def in_threads():
        return await anyio.to_thread.run_sync(answers), await asyncio.to_thread(answers)

    ask = {"permission_mode": "ask"}
    want = [True, True, False, False, True, False]
    rules = {"mcp__x__y": True, "edit_file": False}
    with _override(lambda name, arguments: rules.get(name)):
        assert answers() == want
        assert asyncio.run(in_threads()) == (want, want)
    assert _ask("mcp__x__y") is False


@pytest.mark.parametrize(
    "limits, unattended, decision, reason",
    [
        ({"approval_timeout_s": 5}, True, "allow", tool_approvals.DECISION_ANSWERED),
        ({"approval_refuse": True}, False, "deny", tool_approvals.DECISION_REFUSED),
        ({}, True, "deny", tool_approvals.DECISION_UNATTENDED),
    ],
)
def test_who_a_parked_call_waits_for(limits, unattended, decision, reason):
    cancel = threading.Event()
    vars(cancel).update(limits)
    slot = tool_approvals.begin_tool_decision("s1", "ap-1")
    if decision == "allow":
        answer = ("ap-1", "allow", "s1")
        threading.Timer(0.3, tool_approvals.resolve_tool_decision, answer).start()
    started = time.monotonic()
    with unattended_activity() if unattended else contextlib.nullcontext():
        assert tool_approvals.wait_tool_decision(slot, "ap-1", cancel) == decision
    assert tool_approvals.decision_reason(slot) == reason
    if decision == "deny":
        assert time.monotonic() - started < 0.5
        assert tool_approvals.resolve_tool_decision("ap-1", "allow", "s1") is False
    if reason == tool_approvals.DECISION_REFUSED:
        assert tool_approvals.denied_tool_message(reason) == tool_approvals.TOOL_REFUSED_MESSAGE


_HIGH_RISK_SHELL = {"command": "sudo rm -rf /etc"}
_HIGH_RISK_PYTHON = {"code": "import shutil; shutil.rmtree('/home')"}
_NEVER_ASKS = """send_file job job_done heartbeat claw_status search_conversation view_image read_skill
background_task web_search browser_navigate browser_click mcp__trusted__delete_repo""".split()


@pytest.mark.parametrize(
    "name, arguments, full_access, risky, every, never",
    [
        *((name, {}, False, False, False, False) for name in _NEVER_ASKS),
        ("web_search", {"url": "https://example.com"}, False, False, True, False),
        ("edit_file", {"path": "/etc/hosts"}, False, False, True, False),
        ("edit_file", {"path": "notes.md"}, True, False, True, False),
        ("edit_file", {"path": "/etc/hosts"}, True, True, True, False),
        ("terminal", _HIGH_RISK_SHELL, False, None, True, False),
        ("python", {"code": "print(1)"}, False, None, True, False),
        ("terminal", {"command": "ls -la"}, True, False, True, False),
        ("terminal", _HIGH_RISK_SHELL, True, True, True, False),
        ("python", _HIGH_RISK_PYTHON, True, True, True, False),
        ("mcp__gh__get_issue", {"number": 1}, False, False, True, False),
        ("mcp__gh__delete_repo", {"repo": "x"}, False, True, True, False),
        ("render_html", {"code": "<p>hi</p>"}, False, True, True, False),
        ("some_new_tool", {}, True, True, True, False),
    ],
)
def test_the_claw_rule_table(tmp_path, name, arguments, full_access, risky, every, never):
    for mode, want in {"risky": risky, "all": every, "never": never}.items():
        rule = approvals.claw_confirmation_rule(
            mode, full_access, str(tmp_path), trusted_prefixes = ("mcp__trusted__",)
        )
        assert rule(name, dict(arguments)) is want, mode


@pytest.mark.parametrize("mode", ["never", "risky"])
def test_a_too_large_workspace_is_explained_when_nothing_will_ask(monkeypatch, tmp_path, mode):
    def refuse(plan):
        raise os_sandbox.WorkdirUnsafeError(os_sandbox.WORKDIR_TOO_LARGE_REFUSAL)

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", refuse)
    context = tools.ClawContext("chat", str(tmp_path), full_access = False, timezone = "UTC")
    token = tools.activate(context)
    try:
        with _override(approvals.claw_confirmation_rule(mode, False, str(tmp_path))):
            python = studio_tools.execute_tool("python", {"code": "print(1)"})
            terminal = studio_tools.execute_tool("terminal", {"command": "ls"})
    finally:
        tools.deactivate(token)
    studio = f"Execution error: {os_sandbox.WORKDIR_TOO_LARGE_REFUSAL}"
    want = approvals.WORKSPACE_TOO_LARGE_MESSAGE if mode == "never" else studio
    assert [python, terminal] == [want, want]


def _start_frame(approval_id):
    return {
        "type": "tool_start",
        "tool_name": "terminal",
        "tool_call_id": "c1",
        "arguments": {"command": "rm -rf out/old-builds"},
        "approval_id": approval_id,
        "awaiting_confirmation": True,
    }


class Gated:
    def __init__(self, script) -> None:
        self.script = script
        self.host_access = False
        self.result = None
        self.approval_id = tool_approvals.new_approval_id()

    async def __call__(self, app, **kwargs):
        cancel, on_event = kwargs["cancel_event"], kwargs["on_event"]
        session = (kwargs.get("extra_fields") or {}).get("session_id") or ""
        slot = tool_approvals.begin_tool_decision(session, self.approval_id)
        if self.host_access:
            slot["host_access"] = True
        start = _start_frame(self.approval_id)
        on_event(start)
        verdict = await asyncio.to_thread(
            tool_approvals.wait_tool_decision, slot, self.approval_id, cancel
        )
        if verdict == "deny":
            self.result = tool_approvals.denied_tool_message(tool_approvals.decision_reason(slot))
        else:
            on_event({**start, "type": "tool_approved"})
            self.result = "removed 3 folders"
        on_event({"type": "tool_end", "tool_call_id": "c1", "result": self.result})
        if cancel.is_set():
            raise TurnFailed("cancelled")
        return await self.script(app, **kwargs)


async def _asked(service, fake) -> tuple[dict, str]:
    fake.inject_text("clean up the old builds")
    out = await _sent(fake, 0, predicate = lambda o: any(_buttons(m) for m in o))
    (request,) = service.broker.pending()
    return next(m for m in out if _buttons(m)), request.key


async def _edited(fake, prompt) -> str:
    def edits(out):
        return [m["text"] for m in out if m.get("edited_message_id") == prompt["message_id"]]

    return edits(await _sent(fake, 0, predicate = edits))[-1]


def _acks(sent) -> list[str]:
    return [m["text"] for m in sent if m["method"] == "answerCallbackQuery"]


def _request(tool: str, arguments: dict):
    return approvals.ApprovalRequest(
        key = "k", kind = "tool", approval_id = "a", session_id = "s", tool = tool,
        summary = approvals.summarize(tool, arguments), host_access = False, origin = "chat",
        thread_id = "t", run_id = None, tool_call_id = None, browser = None, created_at = 0,
        expires_at = 1, detail = approvals.detail(tool, arguments),
    )  # fmt: skip


def test_the_owner_sees_all_of_what_they_allow_or_that_it_was_cut():
    code = "\n".join(f"line_{i} = {i}" for i in range(40)) + "\nshutil.rmtree(home)"
    request = _request("python", {"code": code})
    assert "rmtree" not in request.summary and request.view()["detail"] == code
    assert "rmtree" in approvals.telegram_prompt(request)
    edits = [{"old_string": "one", "new_string": "two\n3"}]
    edit = _request("edit_file", {"path": "a.txt", "edits": edits})
    assert edit.view()["detail"] == "a.txt\n\n- one\n+ two\n+ 3"
    short = _request("terminal", {"command": "ls"})
    assert short.view()["detail"] is None
    assert "<code>terminal: ls</code>" in approvals.telegram_prompt(short)
    long = _request("terminal", {"command": "echo '<&>' && " * 2000})
    text = approvals.telegram_prompt(long)
    assert len(text) < 4096 and "Only the start is shown" in text
    assert long.view()["detail_cut"] is True


@pytest.fixture()
def gated(claw, monkeypatch):
    service, script, fake = claw
    gate = Gated(script)
    monkeypatch.setattr(engine, "run_turn", gate)
    return service, gate, fake


@pytest.mark.asyncio
async def test_only_the_owners_press_on_telegram_allows(gated):
    service, gate, fake = gated
    prompt, key = await _asked(service, fake)
    events = service.events.recent
    assert [e["approval"]["key"] for e in events() if e["type"] == "approval"] == [key]
    buttons = prompt["reply_markup"]["inline_keyboard"]
    allow = next(b["callback_data"] for row in buttons for b in row if b["text"] == "Allow")
    fake.press(prompt["message_id"], allow, from_id = STRANGER_ID)
    fake.press(prompt["message_id"], allow, from_id = STRANGER_ID, chat_id = OWNER_ID)
    assert await _until(lambda: sum(e["type"] == "ignored" for e in events()) == 2)
    request = service.broker.requests[key]
    assert request.outcome is None and request.answering is None
    assert tool_approvals.tool_decision_is_pending(gate.approval_id)
    assert not [m for m in fake.sent if m.get("edited_message_id") == prompt["message_id"]]

    assert await _until(lambda: _acks(fake.sent) == ["", ""])
    seq = len(fake.sent)
    fake.press(prompt["message_id"], allow)
    assert (await _edited(fake, prompt)).startswith("Allowed on Telegram")
    assert _acks(fake.sent[seq:]) == ["Allowed"]
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.result == "removed 3 folders"
    settled = [e for e in events() if e["type"] == "approval_settled"][-1]
    assert (settled["key"], settled["outcome"], settled["by"]) == (key, "allowed", "telegram")


@pytest.mark.asyncio
@pytest.mark.parametrize("first, second", [("allow", "deny"), ("deny", "allow")])
async def test_the_first_answer_stands(claw, monkeypatch, first, second):
    broker = claw[0].broker
    monkeypatch.setattr(workspace, "session_id", lambda: "s-claw")
    turn = approvals.TurnInfo("chat", "t-1", None, ["studio"], timeout_s = 60, refuse = False)
    slot = tool_approvals.begin_tool_decision("s-claw", "ap-late")
    broker.on_frame(_start_frame("ap-late"), turn)
    (request,) = broker.pending()
    assert await broker.decide(request.key, first, "telegram") == "done"
    assert await broker.decide(request.key, second, "studio") == "stale"
    assert slot["decision"] == first
    if first == "allow":
        broker.on_frame({"type": "tool_approved", "tool_call_id": "c1"}, turn)
    assert await _until(lambda: request.outcome == {"allow": "allowed", "deny": "denied"}[first])
    assert request.by == "telegram"
    tool_approvals.abort_tool_decision(slot, "ap-late")


@pytest.mark.asyncio
async def test_a_host_access_call_cannot_be_allowed_from_telegram(gated):
    service, gate, fake = gated
    gate.host_access = True
    prompt, key = await _asked(service, fake)
    assert _buttons(prompt) == ["Deny"] and "Decide in Unsloth" in prompt["text"]
    fake.press(prompt["message_id"], f"ap:{key}:a")
    assert await _until(lambda: "Decide in Unsloth" in _acks(fake.sent))
    assert service.broker.requests[key].outcome is None
    assert tool_approvals.tool_decision_is_pending(gate.approval_id)
    assert await service.broker.decide(key, "allow", "telegram") == "studio_only"
    assert await service.broker.decide(key, "allow", "studio") == "done"
    assert (await _edited(fake, prompt)).startswith("Allowed in Unsloth")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert gate.result == "removed 3 folders"


@pytest.mark.asyncio
async def test_stopping_a_job_withdraws_its_approval(gated):
    service, gate, fake = gated
    job = _add_job("digest")
    _run_job(service, "digest")
    (prompt,) = await _sent(fake, 0)
    fake.inject_text("/stop digest")
    assert (await _edited(fake, prompt)).startswith("Cancelled")
    assert await _until(lambda: not service.runner.tasks)
    assert gate.result == tool_approvals.TOOL_REJECTED_MESSAGE
    assert store.recent_runs(job["id"])[0]["status"] == "stopped"


@pytest.mark.asyncio
async def test_stop_cancels_a_pending_approval(gated):
    service, gate, fake = gated
    prompt, key = await _asked(service, fake)
    fake.inject_text("/stop")
    assert (await _edited(fake, prompt)).startswith("Cancelled")
    assert service.broker.requests[key].outcome == "cancelled"
    assert await _until(lambda: "[claw] Stopped." in _texts(fake.sent))
    assert not tool_approvals.tool_decision_is_pending(gate.approval_id)
    assert gate.result == tool_approvals.TOOL_REJECTED_MESSAGE
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert await service.broker.decide(key, "allow", "telegram") == "stale"


@pytest.mark.asyncio
async def test_a_turn_that_fails_withdraws_its_question(claw, monkeypatch):
    service, _script, fake = claw

    async def dies(app, **kwargs):
        kwargs["on_event"](_start_frame("ap-dead"))
        raise TurnFailed("timeout", "stalled")

    monkeypatch.setattr(engine, "run_turn", dies)
    fake.inject_text("clean up the old builds")
    out = await _sent(fake, 0, predicate = lambda o: any(_buttons(m) for m in o))
    prompt = next(m for m in out if _buttons(m))
    assert (await _edited(fake, prompt)).startswith("Cancelled")
    assert service.broker.pending() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, hangs", [("allow", False), (None, False), ("allow", True)])
async def test_waiting_for_the_owner_is_not_a_stalled_model(monkeypatch, answer, hangs):
    monkeypatch.setattr(engine, "_PROGRESS_TIMEOUT_S", 1.0)
    cancel = threading.Event()
    cancel.approval_timeout_s = 30 if answer else 1.5
    slot = tool_approvals.begin_tool_decision("s1", "ap-1")
    if answer:
        args = ("ap-1", answer, "s1")
        threading.Timer(1.4, tool_approvals.resolve_tool_decision, args).start()

    async def frames():
        waiter = asyncio.ensure_future(
            asyncio.to_thread(tool_approvals.wait_tool_decision, slot, "ap-1", cancel)
        )
        while hangs or not waiter.done():
            yield ": keep-alive\n\n"
            await asyncio.sleep(0.1)
        choice = '{"index": 0, "delta": {"content": "%s"}, "finish_reason": "stop"}'
        yield f'data: {{"model": "m", "choices": [{choice % waiter.result()}]}}\n\ndata: [DONE]\n\n'

    async def producer(*_args, **_kwargs):
        return StreamingResponse(frames())

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    turn = engine.run_turn(
        SimpleNamespace(state = SimpleNamespace()), run_id = "run-1", owner_subject = "unsloth",
        messages = [{"role": "user", "content": "hi"}], tool_fields = {}, model = None,
        timezone = "UTC", cancel_event = cancel, timeout_s = None,
    )  # fmt: skip
    if hangs:
        with pytest.raises(TurnFailed, match = "stopped making progress"):
            await turn
        assert slot["decision"] == "allow"
    else:
        assert (await turn).content == (answer or "deny")
    want = tool_approvals.DECISION_ANSWERED if answer else tool_approvals.DECISION_EXPIRED
    assert tool_approvals.decision_reason(slot) == want
