# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Claw window and Telegram as two channels into one queue and one conversation."""

from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import conversation, engine, store
from core.claw import service as claw_service
from core.claw.channels.base import Inbound
from core.claw.models import ModelKeeper

from ._fake_telegram_api import OWNER_ID
from .test_claw_service import (  # noqa: F401
    TOKEN,
    Script,
    _inbound_statuses,
    _sent,
    _texts,
    _until,
    _window,
    claw,
    fake,
)


def _thread_messages() -> list[dict]:
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    thread = store.get_state(conversation.THREAD_STATE_KEY)
    return _shown_branch(studio_db.list_chat_messages(thread))


@pytest.mark.asyncio
async def test_a_window_turn_reads_the_same_on_telegram(claw):
    """The owner's window message is quoted on Telegram under a label, then the reply follows."""
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "Hello from the window turn."
    await _window(service, "hi from the window\n<b>not a tag</b> & *not bold*")
    out = await _sent(fake, 0, count = 2)
    assert [(m["method"], m["parse_mode"]) for m in out] == [("sendMessage", "HTML")] * 2
    assert _texts(out) == [
        "<b>You, in Unsloth Studio:</b>\n<blockquote>hi from the window\n"
        "&lt;b&gt;not a tag&lt;/b&gt; &amp; *not bold*</blockquote>",
        "Hello from the window turn.",
    ]
    assert await _until(lambda: store.outbox_count() == 0)
    roles = [
        (m["role"], (m.get("metadata") or {}).get("claw", {}).get("channel"))
        for m in _thread_messages()
    ]
    assert roles == [("user", "studio"), ("assistant", None)]
    reply = _thread_messages()[-1]
    assert reply["content"][-1]["text"] == "Hello from the window turn."
    assert reply["metadata"]["claw"]["origins"] == ["studio"]
    assert reply["metadata"]["generationSettled"] is True


@pytest.mark.asyncio
async def test_a_window_message_brings_its_files_and_long_text_to_telegram(claw):
    from core.claw import files, workspace

    service, script, fake = claw
    saved = workspace.write_new_file("inbox/d/notes.txt", b"one\ntwo\n")
    info = files.describe_file(saved, b"one\ntwo\n", "text/plain")
    long = "word " * 1200
    await service.receive(
        Inbound(
            channel = "studio",
            key = "studio:with-a-file",
            text = long,
            files = [info],
            sent_at = store.now_ms(),
        )
    )
    out = await _sent(fake, 0, count = 4)
    assert [m["method"] for m in out] == [
        "sendMessage",
        "sendMessage",
        "sendDocument",
        "sendMessage",
    ]
    assert out[0]["text"].startswith("<b>You, in Unsloth Studio:</b>\n<blockquote>word word")
    assert out[1]["text"].startswith("<blockquote>word") and out[1]["text"].endswith(
        "</blockquote>"
    )
    assert "".join(_texts(out[:2])).count("word") == 1200
    (upload,) = out[2]["files"].values()
    assert upload["filename"] == "notes.txt" and upload["size"] == 8
    assert out[3]["text"] == "ok"
    # Sent from a staged copy, as send_file sends, not from the workspace tools can change.
    staged = list((claw_config.claw_home() / "sent").glob("*/notes.txt"))
    assert len(staged) == 1 and staged[0].read_bytes() == b"one\ntwo\n"


@pytest.mark.asyncio
async def test_a_telegram_message_is_not_echoed_back_to_telegram(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "phone answer"
    fake.inject_text("from the phone")
    out = await _sent(fake, 0)
    await asyncio.sleep(0.3)
    assert _texts([m for m in fake.sent if m["method"] != "sendChatAction"]) == ["phone answer"]
    assert _texts(out) == ["phone answer"]


@pytest.mark.asyncio
async def test_a_mixed_batch_is_one_turn_with_one_telegram_reply(claw):
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, context, thread: f"answer {len(script.calls)}"
    await _window(service, "first, from the window")
    assert await _until(lambda: service.lane.turn_active)
    await _window(service, "second, from the window")
    fake.inject_text("third, from the phone")
    out = await _sent(fake, 0, predicate = lambda o: "answer 2" in _texts(o), timeout = 15)
    # Each window message is quoted when its turn starts; the phone's own one is not echoed.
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


@pytest.mark.asyncio
async def test_new_from_the_window_moves_telegram_to_the_new_conversation(claw):
    service, script, fake = claw
    fake.inject_text("hello")
    await _sent(fake, 0)
    first = store.get_state(conversation.THREAD_STATE_KEY)
    seq = len(fake.sent)
    replies: list[str] = []

    async def reply(line, markdown = False):
        replies.append(line)

    await service.run_command("studio", "/new", reply)
    assert replies == []
    out = await _sent(fake, seq)
    assert _texts(out) == ["New conversation started from Unsloth Studio."]
    second = store.get_state(conversation.THREAD_STATE_KEY)
    assert second != first
    assert any(e["type"] == "conversation_changed" for e in service.events.recent())
    seq = len(fake.sent)
    fake.inject_text("in the new one")
    await _sent(fake, seq)
    history = script.calls[-1]["messages"][1:]
    assert len(history) == 1 and history[0]["content"].endswith("in the new one")
    assert script.calls[-1]["thread_id"] == second


@pytest.mark.asyncio
async def test_commands_answer_at_their_origin(claw):
    service, script, fake = claw
    replies: list[tuple[str, bool]] = []

    async def reply(line, markdown = False):
        replies.append((line, markdown))

    await service.run_command("studio", "/status", reply)
    assert replies and replies[0][1] is True and "**Ready**" in replies[0][0]
    await asyncio.sleep(0.3)
    assert [m for m in fake.sent if m["method"] != "sendChatAction"] == []
    fake.inject_text("/jobs")
    out = await _sent(fake, 0)
    assert "jobs" in _texts(out)[0].lower()


@pytest.mark.asyncio
async def test_a_telegram_outage_does_not_hold_back_the_window(claw, monkeypatch):
    service, script, fake = claw
    from core.claw import delivery

    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)

    async def unreachable(*args, **kwargs):
        from core.claw.channels.telegram import TelegramError
        raise TelegramError("sendMessage", 0, "network error: down")

    monkeypatch.setattr(service.telegram.client, "send_html_chunk", unreachable)
    fake.inject_text("from the phone, while Telegram cannot be reached")
    assert await _until(lambda: store.outbox_count() == 1)
    script.reply = lambda messages, context, thread: "window answer"
    await _window(service, "from the window")
    assert await _until(lambda: _inbound_statuses() == ["done", "done"])
    assert _thread_messages()[-1]["content"][-1]["text"] == "window answer"
    # Telegram's copy of the whole conversation waits for it, in order.
    pending = store.pending_outbox("telegram")
    assert [row["source"] for row in pending] == ["reply", "message", "reply"]


@pytest.mark.asyncio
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
    # Telegram followed the turn, so it hears that it stopped.
    out = await _sent(fake, 0, count = 2)
    assert _texts(out) == [
        "<b>You, in Unsloth Studio:</b>\n<blockquote>write a long answer</blockquote>",
        "[claw] Stopped.",
    ]
    # The window marks the kept reply stopped in the thread, so no card repeats it.
    assert service.status()["notices"] == []


@pytest.mark.asyncio
async def test_a_window_turn_stopped_before_its_reply_gets_a_card(claw, monkeypatch):
    service, script, fake = claw
    from core.claw import lane
    from core.claw.engine import TurnFailed

    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (60,))
    script.reply = lambda messages, context, thread: TurnFailed("connection", "reset")
    await _window(service, "hello")
    # The failed attempt's reply is dropped; the lane waits to retry with none open.
    assert await _until(lambda: script.calls and service.lane.mirror is None)
    service.lane.request_stop()
    assert await _until(
        lambda: [n["text"] for n in service.status()["notices"]] == ["Reply stopped."]
    )
    out = await _sent(fake, 0, predicate = lambda o: "[claw] Stopped." in _texts(o))
    assert _texts(out)[-1] == "[claw] Stopped."


@pytest.mark.asyncio
async def test_stopping_a_turn_that_waits_for_a_model_clears_the_model_notice(claw, monkeypatch):
    import core.inference.llama_keepwarm as keepwarm

    service, script, fake = claw

    async def none(self):
        return {"ready": False, "loading": False, "model": None, "context": 0, "vision": False}

    monkeypatch.setattr(ModelKeeper, "model_state", none)
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)
    await _window(service, "hello")

    def model_notices() -> list:
        return [n for n in service.status()["notices"] if n.get("kind") == "model"]

    assert await _until(lambda: len(model_notices()) == 1, 10)
    service.lane.request_stop()
    assert await _until(lambda: not model_notices(), 10)


@pytest_asyncio.fixture()
async def bare(tmp_path, monkeypatch):
    """A claw with no Telegram at all."""
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    script = Script()
    monkeypatch.setattr(engine, "run_turn", script)

    async def ready(self):
        return {"ready": True, "loading": False, "model": "m", "context": 8192, "vision": False}

    monkeypatch.setattr(ModelKeeper, "model_state", ready)
    service = claw_service.ClawService(None)
    yield service, script
    await service.stop()


@pytest.mark.asyncio
async def test_a_window_turn_without_telegram_answers_in_the_window(bare):
    service, script = bare
    script.reply = lambda messages, context, thread: "window only"
    await service.start(owner_subject = "unsloth")
    assert service.telegram is None
    await _window(service, "hello")
    assert await _until(lambda: _inbound_statuses() == ["done"])
    assert _thread_messages()[-1]["content"][-1]["text"] == "window only"
    assert store.outbox_count() == 0


@pytest.mark.asyncio
async def test_a_refused_token_leaves_the_claw_running_with_telegram_in_error(bare, fake):
    service, script = bare
    config = claw_config.load_config()
    config["telegram"].update(
        {"api_base": fake.base, "owner_user_id": OWNER_ID, "owner_chat_id": OWNER_ID}
    )
    claw_config.save_config(config)
    claw_config.save_token("999:" + "x" * 35)  # not the fake's token: 401
    status = await service.start(owner_subject = "unsloth")
    assert status["running"]
    telegram = status["channels"]["telegram"]
    assert telegram["token_set"] and telegram["paired"] and not telegram["connected"]
    assert "Unauthorized" in (telegram["last_error"] or "")
    assert "x" * 35 not in str(status)


@pytest.mark.asyncio
async def test_the_windows_model_notice_follows_the_model(claw, monkeypatch):
    """No model, then one loading, then ready: the window's notice goes once a model loads (its
    status line says so), while Telegram keeps its single notice."""
    import core.inference.llama_keepwarm as keepwarm

    service, script, fake = claw
    states = iter(["none", "none", "loading", "loading", "ready"])
    current = {"state": "none"}

    async def state(self):
        current["state"] = next(states, "ready")
        return {
            "ready": current["state"] == "ready",
            "loading": current["state"] == "loading",
            "model": "unsloth/Qwen4-8B-GGUF" if current["state"] != "none" else None,
            "context": 8192,
            "vision": False,
        }

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)
    fake.inject_text("hello?")

    def window_notice() -> str:
        notices = [n for n in service.status()["notices"] if n.get("kind") == "model"]
        return notices[-1]["text"] if notices else ""

    assert await _until(lambda: window_notice().startswith("No model is loaded"), 10)
    assert "Settings › Model" in window_notice()
    assert await _until(lambda: window_notice() == "", 15)
    sent = [m.get("text") for m in fake.sent if m["method"] == "sendMessage"]
    assert (
        sent.count("[claw] No model is loaded in Unsloth Studio. Load one, or send /model ID.") == 1
    )
    assert not any("is loading" in (text or "") for text in sent)
