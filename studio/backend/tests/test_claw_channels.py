# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.claw import config as claw_config
from core.claw import conversation, delivery, store
from core.claw.channels.telegram import TelegramError
from core.scheduled_tasks.scheduler import _shown_branch
from storage import studio_db

from .test_claw_service import (  # noqa: F401
    _inbound_statuses,
    _sent,
    _texts,
    _until,
    _window,
    claw,
    fake,
)

pytestmark = pytest.mark.asyncio


def _thread_messages() -> list[dict]:
    thread = store.get_state(conversation.THREAD_STATE_KEY)
    return _shown_branch(studio_db.list_chat_messages(thread))


async def test_a_mixed_batch_is_one_turn_with_one_telegram_reply(claw):
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, context, thread: f"answer {len(script.calls)}"
    await _window(service, "first, from the window")
    assert await _until(lambda: service.lane.turn_active)
    await _window(service, "second, from the window")
    fake.inject_text("third, from the phone")
    out = await _sent(fake, 0, predicate = lambda o: "answer 2" in _texts(o), timeout = 15)
    assert [text.split("<blockquote>")[-1] for text in _texts(out)] == [
        "first, from the window</blockquote>",
        "answer 1",
        "second, from the window</blockquote>",
        "answer 2",
    ]
    assert len(script.calls) == 2
    last = script.calls[-1]["messages"][-1]["content"]
    assert "second, from the window" in last and "third, from the phone" in last
    users = [m for m in _thread_messages() if m["role"] == "user"]
    assert [m["metadata"]["claw"]["channel"] for m in users] == ["studio", "studio", "telegram"]
    assert _thread_messages()[-1]["metadata"]["claw"]["origins"] == ["studio", "telegram"]


async def test_new_from_the_window_moves_telegram_to_the_new_conversation(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "phone answer"
    fake.inject_text("hello")
    await _sent(fake, 0)
    first = store.get_state(conversation.THREAD_STATE_KEY)

    async def no_reply(line, markdown = False):
        raise AssertionError(line)

    await service.run_command("studio", "/new", no_reply)
    out = await _sent(fake, 0, count = 2)
    assert _texts(out) == ["phone answer", "New conversation started from Unsloth."]
    second = store.get_state(conversation.THREAD_STATE_KEY)
    assert second != first
    assert any(e["type"] == "conversation_changed" for e in service.events.recent())
    fake.inject_text("in the new one")
    await _sent(fake, 0, count = 3)
    (message,) = script.calls[-1]["messages"][1:]
    assert message["content"].endswith("in the new one")
    assert script.calls[-1]["thread_id"] == second


async def test_a_telegram_outage_does_not_hold_back_the_window(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)

    async def unreachable(*args, **kwargs):
        raise TelegramError("sendMessage", 0, "network error: down")

    monkeypatch.setattr(service.telegram.client, "send_html_chunk", unreachable)
    fake.inject_text("from the phone, while Telegram cannot be reached")
    assert await _until(lambda: store.outbox_count() == 1)
    script.reply = lambda messages, context, thread: "window answer"
    await _window(service, "from the window")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert _thread_messages()[-1]["content"][-1]["text"] == "window answer"
    pending = store.pending_outbox("telegram")
    assert [row["source"] for row in pending] == ["reply", "message", "reply"]


async def test_a_stopped_window_turn_keeps_what_it_streamed(claw):
    service, script, fake = claw
    script.delay = 5.0
    await _window(service, "write a long answer")
    assert await _until(lambda: service.lane.mirror is not None)
    service.lane.request_stop()
    assert await _until(lambda: _inbound_statuses() == ["done"])
    reply = _thread_messages()[-1]
    assert reply["metadata"]["generationStatus"] == "cancelled"
    assert reply["metadata"]["incomplete"] == {"reason": "cancelled"}
    out = await _sent(fake, 0, count = 2)
    asked = "<b>You, in Unsloth:</b>\n<blockquote>write a long answer</blockquote>"
    assert _texts(out) == [asked, "[claw] Stopped."]
    assert service.status()["notices"] == []


async def test_a_refused_token_leaves_the_claw_running_with_telegram_in_error(claw):
    service, _, _ = claw
    await service.stop()
    claw_config.save_token("999:" + "x" * 35)
    status = await service.start(owner_subject = "unsloth")
    telegram = status["channels"]["telegram"]
    assert status["running"] and telegram["token_set"] and telegram["paired"]
    assert not telegram["connected"] and "Unauthorized" in telegram["last_error"]
    assert "x" * 35 not in str(status)
