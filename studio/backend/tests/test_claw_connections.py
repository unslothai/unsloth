# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from core.claw import engine, lane, store
from core.claw.channels.studio import recent_notices
from core.claw.conversation import USAGE_PREFIX, Conversation
from core.claw.engine import TurnFailed
from core.claw.models import ModelKeeper
from core.inference import openai_codex_client, studio_tool_loop
from state import tool_approvals
from storage import providers_db

from .test_claw_service import _until, _window, claw, fake, fresh_provider_clients  # noqa: F401
from .test_external_disconnect_watcher_teardown import _codex_provider

pytestmark = pytest.mark.asyncio

MODEL = "gpt-test"
REAL_TURN = engine.run_turn
_CALL = {
    "index": 0,
    "id": "c1",
    "type": "function",
    "function": {"name": "terminal", "arguments": '{"command": "ls"}'},
}


def _answer(body) -> dict:
    results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
    return {"content": results[-1]} if results else {"tool_calls": [_CALL]}


def _frames(delta) -> list[str]:
    finish = "tool_calls" if "tool_calls" in delta else "stop"
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return [f"data: {json.dumps({'choices': [choice]})}", "data: [DONE]"]


class _Provider(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        self.server.lookups += 1
        if self.server.mode == "lookup":
            self.server.hung_up = bool(select.select([self.connection], [], [], 15)[0])
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.requests.append(body)
        if server.mode == "retry":
            self.send_error(503)
            return
        if server.mode == "text_only" and "image_url" in json.dumps(body):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "image input is not supported"}}')
            return
        if server.mode != "first_byte":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
        if server.mode == "tool":
            self.wfile.write(
                "".join(f"{line}\n\n" for line in _frames(server.answer(body))).encode()
            )
            return
        if server.mode == "streaming":
            chunk = {"choices": [{"index": 0, "delta": {"content": "half"}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        server.hung_up = bool(select.select([self.connection], [], [], 15)[0])


@pytest.fixture()
def provider():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.daemon_threads = True
    server.requests, server.lookups, server.mode, server.hung_up = [], 0, "tool", False
    server.answer = _answer
    threading.Thread(target = server.serve_forever, daemon = True).start()
    providers_db.create_provider(
        id = "conn-1", provider_type = "custom", display_name = "Connection",
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1", models = [MODEL],
    )  # fmt: skip
    yield server
    server.shutdown()
    server.server_close()


def _codex(monkeypatch) -> str:
    model = _codex_provider(monkeypatch)

    async def stream(self, *, messages, **_kwargs):
        for line in _frames(_answer({"messages": messages})):
            yield line

    monkeypatch.setattr(openai_codex_client.OpenAICodexClient, "stream", stream)
    return model


def _turn(
    cancel,
    events,
    model = f"external::conn-1::{MODEL}",
    tools = True,
    messages = ({"role": "user", "content": "hi"},),
    tool_fields = {},
    **extra,
):
    return engine.run_turn(
        SimpleNamespace(state = SimpleNamespace()), run_id = "run-1", owner_subject = "unsloth",
        messages = list(messages), model = model, timezone = "UTC",
        tool_fields = {
            "enable_tools": tools, "enabled_tools": ["terminal"], "permission_mode": "off",
            "confirm_tool_calls": True, "run_tools_locally": True, **tool_fields,
        },
        cancel_event = cancel, timeout_s = None, extra_fields = {"session_id": "s1", **extra},
        on_event = events.append, confirmation_rule = lambda name, arguments: cancel.asks,
    )  # fmt: skip


def _cancel(asks = True, **settings) -> threading.Event:
    cancel = threading.Event()
    vars(cancel).update({"approval_timeout_s": 30, "asks": asks, **settings})
    return cancel


def _asked(events) -> str:
    return next((e["approval_id"] for e in events if e.get("awaiting_confirmation")), "")


@pytest.mark.parametrize("connection", ["custom", "codex"])
@pytest.mark.parametrize(
    "answer, settings, reply",
    [
        ("allow", {}, "3 files"),
        ("deny", {}, tool_approvals.TOOL_REJECTED_MESSAGE),
        (None, {"approval_timeout_s": 1}, tool_approvals.TOOL_APPROVAL_EXPIRED_MESSAGE),
        (None, {"approval_refuse": True}, tool_approvals.TOOL_REFUSED_MESSAGE),
    ],
)
async def test_a_connection_asks_as_the_settings_say(
    provider, monkeypatch, connection, answer, settings, reply
):
    monkeypatch.setattr(studio_tool_loop, "execute_tool", lambda *_a, **_kw: "3 files")
    model = _codex(monkeypatch) if connection == "codex" else MODEL
    cancel, events = _cancel(**settings), []
    turn = asyncio.ensure_future(_turn(cancel, events, f"external::conn-1::{model}"))
    if answer:
        assert await _until(lambda: _asked(events) or turn.done())
        monkeypatch.setattr(engine, "_PROGRESS_TIMEOUT_S", 1.2)
        await asyncio.sleep(1.5)
        assert tool_approvals.resolve_tool_decision(_asked(events), answer, "s1")
    assert (await turn).content == reply
    assert not cancel.is_set()


@pytest.mark.parametrize("refuse", [False, True])
async def test_a_picture_that_costs_money_is_asked_about_or_refused(provider, monkeypatch, refuse):
    from core.inference import hosted_images

    made = []
    monkeypatch.setattr(hosted_images, "is_charged", lambda *_a: True)
    monkeypatch.setattr(
        studio_tool_loop, "execute_tool", lambda name, *_a, **_kw: made.append(name) or "a cat"
    )
    call = {"name": "generate_image", "arguments": '{"prompt": "a cat"}'}
    provider.answer = lambda body: {
        **_answer(body),
        **(
            {}
            if body["messages"][-1]["role"] == "tool"
            else {"tool_calls": [{**_CALL, "function": call}]}
        ),
    }
    pictures = {"enabled_tools": ["generate_image"], "image_generator": "external::conn-1::flux"}
    # Nothing else asks here: the permission is Run automatically.
    cancel, events = _cancel(asks = False, **({"approval_refuse": True} if refuse else {})), []
    turn = asyncio.ensure_future(_turn(cancel, events, tool_fields = pictures))
    if not refuse:
        assert await _until(lambda: _asked(events) or turn.done())
        (start,) = [e for e in events if e.get("awaiting_confirmation")]
        assert start["paid_picture"]["provider"] == "Connection"
        assert tool_approvals.resolve_tool_decision(_asked(events), "allow", "s1")
    assert (await turn).content == (tool_approvals.TOOL_REFUSED_MESSAGE if refuse else "a cat")
    assert made == ([] if refuse else ["generate_image"])


@pytest.mark.parametrize(
    "phase", ["lookup", "first_byte", "no_tools", "streaming", "retry", "tool", "approval"]
)
async def test_stop_ends_a_connection_turn_and_its_request(provider, monkeypatch, phase):
    provider.mode = {"approval": "tool", "no_tools": "first_byte"}.get(phase, phase)
    running, ended = threading.Event(), threading.Event()

    def execute(*_args, **kwargs):
        running.set()
        if kwargs["cancel_event"].wait(10):
            ended.set()
        return "stopped"

    monkeypatch.setattr(studio_tool_loop, "execute_tool", execute)
    cancel, events = _cancel(asks = phase == "approval"), []
    turn = asyncio.ensure_future(_turn(cancel, events, tools = phase != "no_tools"))
    ready = {
        "lookup": lambda: provider.lookups,
        "tool": running.is_set,
        "approval": lambda: _asked(events),
    }
    assert await _until(ready.get(phase, lambda: provider.requests))
    await asyncio.sleep(0.3)
    stopped_at = time.monotonic()
    cancel.set()
    with pytest.raises(TurnFailed) as failure:
        await asyncio.wait_for(turn, 5)
    assert failure.value.code == "cancelled" and time.monotonic() - stopped_at < 2
    if phase in ("lookup", "first_byte", "no_tools", "streaming"):
        assert await _until(lambda: provider.hung_up, 2)
    if phase == "streaming":
        assert failure.value.partial == [{"type": "text", "text": "half"}]
    assert await _until(ended.is_set, 2 if phase == "tool" else 0) is (phase == "tool")
    assert not tool_approvals.tool_decision_is_pending(_asked(events))
    assert len(provider.requests) == (phase != "lookup")


async def test_a_silent_provider_still_counts_as_stalled(provider, monkeypatch):
    provider.mode = "first_byte"
    turn = asyncio.create_task(_turn(_cancel(), []))
    assert await _until(lambda: provider.requests)
    monkeypatch.setattr(engine, "_PROGRESS_TIMEOUT_S", 0.5)
    with pytest.raises(TurnFailed, match = "stopped making progress"):
        await asyncio.wait_for(turn, 10)
    assert await _until(lambda: provider.hung_up, 2)


async def test_a_dead_connection_is_named_at_once_and_at_the_end(claw, provider, monkeypatch):  # noqa: F811
    service, script, _fake = claw
    provider.shutdown()
    provider.server_close()
    cancel = _cancel()
    with pytest.raises(TurnFailed) as failed:
        await REAL_TURN(
            SimpleNamespace(state = SimpleNamespace()), run_id = "run-1", owner_subject = "unsloth",
            messages = [{"role": "user", "content": "hi"}], model = f"external::conn-1::{MODEL}",
            timezone = "UTC", tool_fields = {}, cancel_event = cancel, timeout_s = None,
        )  # fmt: skip
    failure = failed.value
    assert (
        failure.code == "connection" and "connection Connection did not answer" in failure.message
    )

    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (0.6, 0.1))
    script.reply = lambda *_: failure
    service.config["model"] = f"external::conn-1::{MODEL}"
    await _window(service, "hello")

    def notices(kind: str) -> list[str]:
        return [item["text"] for item in recent_notices() if item["kind"] == kind]

    assert await _until(lambda: notices("retry"))
    assert "did not answer" in notices("retry")[0] and "Trying again" in notices("retry")[0]
    assert await _until(lambda: notices("turn") and not notices("retry"))
    assert len(script.calls) == 3 and "did not answer" in notices("turn")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("window, of", [(None, ""), (32768, " of 32.8k")])
async def test_the_context_of_a_connection_is_what_its_last_reply_used(
    claw,  # noqa: F811
    monkeypatch,
    window,
    of,
):
    service, _, fake = claw
    cloud = {"ready": True, "loading": False, "model": f"external::conn-1::{MODEL}"}

    async def state(keeper, model = None):
        return {**cloud, "context": window, "vision": False}

    async def count(self, body, context):
        return 400, "No GGUF model loaded. Load a GGUF model first."

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    monkeypatch.setattr(Conversation, "count_tokens", count)
    assert (await service.conversation.context_report()).startswith("No reply in this conversation")
    thread = service.conversation.ensure_thread()
    store.set_state(USAGE_PREFIX + thread, {"tokens": 1900, "at": store.now_ms()})
    said = await service.conversation.context_report()
    assert said.startswith(f"Context after the last reply: 1.9k{of} tokens")
    assert "?" not in said and "GGUF" not in said
