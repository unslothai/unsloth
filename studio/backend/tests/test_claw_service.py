# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ClawService end to end against the fake Bot API, with the model replaced by a script.

Covers the chat lane (replies, bursts, retries, /stop, /retry), job delivery policies, failure
notices, file sends and strangers, without a GPU.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import conversation, delivery, engine, lane
from core.claw import service as claw_service
from core.claw import store, tools, workspace
from core.claw.channels.base import Inbound
from core.claw.lane import ChatLane
from core.claw.models import ModelKeeper
from core.claw.runner import JobRunner
from core.claw.engine import TurnFailed, TurnResult
from ._fake_telegram_api import OWNER_ID, STRANGER_ID, FakeTelegram

TOKEN = "123456789:TEST_token_for_the_claw_service_tests_x"


class Script:
    """Stands in for engine.run_turn: `reply(messages, context, thread_id)` returns text or raises."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply: Callable[[list[dict], Optional[tools.ClawContext], str], Any] = (
            lambda m, c, t: "ok"
        )
        self.delay = 0.0
        self.finish_reason = None
        self.replay: dict = {}
        self.steps: list = []

    async def __call__(
        self,
        app,
        *,
        run_id,
        owner_subject,
        messages,
        tool_fields,
        model,
        timezone,
        cancel_event,
        timeout_s,
        extra_fields = None,
        private_attrs = None,
        sampling = None,
        claw_context = None,
        on_text = None,
        on_event = None,
        confirmation_rule = None,
    ):
        thread_id = (extra_fields or {}).get("thread_id")
        context = claw_context
        self.calls.append(
            {
                "messages": messages,
                "thread_id": thread_id,
                "tools": tool_fields,
                "kind": context.kind if context else None,
                "extra": extra_fields or {},
                "cancel": cancel_event,
                "model": model,
                "timeout": timeout_s,
            }
        )
        if cancel_event.is_set():
            # What engine.run_turn makes of the CancelledError Studio's gate raises for it.
            raise TurnFailed("cancelled")
        for part in self.steps:
            if on_text is not None and part.get("type") == "text":
                on_text(part["text"])  # as the engine does when the model moves on to a tool call
        waited = 0.0
        while waited < self.delay:
            if cancel_event.is_set():
                raise TurnFailed("cancelled")
            await asyncio.sleep(0.05)
            waited += 0.05
        token = tools.activate(context)
        try:
            text = self.reply(messages, context, thread_id)
        finally:
            tools.deactivate(token)
        if isinstance(text, TurnFailed) and text.code == "timeout":
            # The engine sets the request's event when a turn times out.
            cancel_event.set()
        if isinstance(text, BaseException):
            raise text
        now = store.now_ms()
        return TurnResult(
            content = text,
            reasoning = "",
            model = "fake-model",
            checkpoint = "fake-model",
            gguf_variant = None,
            provider = None,
            steps = self.steps,
            reasoning_durations = [],
            replay = self.replay,
            usage = {"prompt_tokens": 100},
            started_at = now,
            finished_at = now + 1,
            finish_reason = self.finish_reason,
        )


@pytest.fixture()
def fake(tmp_path):
    server = FakeTelegram(token = TOKEN, upload_dir = tmp_path / "uploads")
    server.base = server.start()
    yield server
    server.stop()


@pytest_asyncio.fixture()
async def claw(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    config = claw_config.load_config()
    config["timezone"] = "Europe/Berlin"
    config["telegram"].update(
        {"api_base": fake.base, "owner_user_id": OWNER_ID, "owner_chat_id": OWNER_ID}
    )
    claw_config.save_config(config)
    claw_config.save_token(TOKEN)
    script = Script()
    monkeypatch.setattr(engine, "run_turn", script)

    async def ready(self):
        return {
            "ready": True,
            "loading": False,
            "model": "fake-model",
            "context": 32768,
            "vision": False,
        }

    monkeypatch.setattr(ModelKeeper, "model_state", ready)
    service = claw_service.ClawService(None)
    lease = str(uuid.uuid4())
    queue = service.events.subscribe(lease)
    await service.start(lease_id = lease, owner_subject = "unsloth")
    try:
        yield service, script, fake
    finally:
        service.events.unsubscribe(queue)
        await service.stop()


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


async def _sent(
    fake: FakeTelegram,
    seq: int,
    count: int = 1,
    timeout: float = 10.0,
    predicate = None,
) -> list[dict]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"]
        if len(out) >= count and (predicate is None or predicate(out)):
            return out
        await asyncio.sleep(0.05)
    return [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"]


def _texts(out: list[dict]) -> list[str]:
    return [m.get("text") or m.get("caption") or "" for m in out]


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


def _window(
    service,
    text: str,
    client_id: str = "",
):
    return service.receive(
        Inbound(
            channel = "studio",
            key = f"studio:{client_id or uuid.uuid4()}",
            text = text,
            sent_at = store.now_ms(),
        )
    )


def _buttons(message: dict) -> list[str]:
    markup = message.get("reply_markup") or {}
    return [button["text"] for row in markup.get("inline_keyboard") or [] for button in row]


@pytest.mark.asyncio
async def test_reply_is_delivered_and_saved(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "**Hello** <you> & welcome"
    fake.inject_text("hi")
    out = await _sent(fake, 0)
    assert out[0]["method"] == "sendMessage" and out[0]["parse_mode"] == "HTML"
    assert out[0]["text"] == "<b>Hello</b> &lt;you&gt; &amp; welcome"
    call = script.calls[0]
    assert call["kind"] == "chat"
    assert call["messages"][0]["role"] == "system" and "# SOUL.md" in call["messages"][0]["content"]
    assert call["messages"][-1]["role"] == "user" and call["messages"][-1]["content"].endswith(
        "\nhi"
    )
    assert (
        call["messages"][-1]["content"].startswith("[")
        and "Europe/Berlin" in call["messages"][-1]["content"]
    )
    assert call["tools"]["permission_mode"] == "off" and "python" in call["tools"]["enabled_tools"]
    from storage import studio_db

    thread = store.get_state(conversation.THREAD_STATE_KEY)
    saved = studio_db.list_chat_messages(thread)
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert (
        call["extra"]["thread_id"] == thread and call["extra"]["user_message_id"] == saved[0]["id"]
    )


@pytest.mark.asyncio
async def test_a_reply_goes_under_the_message_it_answers(claw):
    """A browser message added mid-turn does not take the Telegram answer."""
    from storage import studio_db

    service, script, fake = claw
    thread = store.get_state(conversation.THREAD_STATE_KEY)

    def reply(messages, context, thread_id):
        leaf = studio_db.list_chat_messages(thread_id)[-1]
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": "browser-1",
                    "threadId": thread_id,
                    "parentId": leaf["id"],
                    "role": "user",
                    "content": [{"type": "text", "text": "from the browser"}],
                    "createdAt": store.now_ms(),
                }
            ],
            return_rows = False,
        )
        return "answer"

    script.reply = reply
    fake.inject_text("from telegram")
    await _sent(fake, 0)
    saved = {m["id"]: m for m in studio_db.list_chat_messages(thread)}
    answer = next(m for m in saved.values() if m["role"] == "assistant")
    assert saved[answer["parentId"]]["content"][0]["text"].endswith("from telegram")


@pytest.mark.asyncio
async def test_an_answer_written_before_the_last_tool_call_is_sent(claw):
    """The model answers, then edits a memory file and closes with one line: the owner gets the
    answer as its own message when the model moves on, then the line after the last tool call."""
    service, script, fake = claw
    script.steps = [
        {"type": "reasoning", "text": "Read it first."},
        {"type": "text", "text": "All three runners passed."},
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "edit_file",
            "args": {},
            "result": "ok",
        },
    ]
    script.reply = lambda messages, context, thread: "Memory updated."
    fake.inject_text("Did the nightly build pass?")
    out = await _sent(fake, 0, count = 2)
    assert _texts(out) == ["All three runners passed.", "Memory updated."]


@pytest.mark.asyncio
async def test_chat_tool_call_limit_comes_from_the_config(claw):
    """chat.max_tool_calls sets how many tool calls a reply may make; jobs keep Studio's default."""
    service, script, fake = claw
    from core.claw import jobs

    fake.inject_text("one")
    await _sent(fake, 0)
    assert script.calls[-1]["extra"]["max_tool_calls_per_message"] == 50
    for value, sent in ((200, 200), (0, 1), (99999, 9999), ("many", 50)):
        service.config["chat"] = {"max_tool_calls": value}
        seq = len(fake.sent)
        fake.inject_text("again")
        await _sent(fake, seq)
        assert script.calls[-1]["extra"]["max_tool_calls_per_message"] == sent, value
    jobs.manage({"action": "add", "name": "probe", "schedule": "every 2h", "goal": "x"}, "UTC")
    _run_job(service, "probe")
    await _job_finished(service, "probe", 1)
    job_call = next(c for c in script.calls if c["kind"] != "chat")
    assert "max_tool_calls_per_message" not in job_call["extra"]


@pytest.mark.asyncio
async def test_text_before_a_tool_call_goes_out_before_the_turn_ends(claw):
    """The owner reads what the model said before a tool call while the call still runs."""
    service, script, fake = claw
    script.steps = [
        {"type": "text", "text": "Checking the disk."},
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "terminal",
            "args": {},
            "result": "x",
        },
    ]
    script.delay = 2.0  # the turn is still running after its first text went out

    def reply(messages, context, thread):
        return ""  # the model ends on the tool call: nothing after it

    script.reply = reply
    fake.inject_text("How much disk is free?")
    out = await _sent(fake, 0)
    assert _texts(out) == ["Checking the disk."] and service.lane.turn_active
    assert await _wait_status(["done"]) == ["done"]
    await asyncio.sleep(0.5)
    assert _texts(await _sent(fake, 0)) == ["Checking the disk."]  # no empty-reply notice


@pytest.mark.asyncio
async def test_stranger_and_group_messages_are_ignored(claw):
    service, script, fake = claw
    fake.inject_text("hello", from_id = STRANGER_ID)
    fake.inject_text("hello group", from_id = OWNER_ID, chat_id = -100)
    await asyncio.sleep(1.5)
    assert [m for m in fake.sent if m["method"] != "sendChatAction"] == []
    assert script.calls == []
    assert sum(e["type"] == "ignored" for e in service.events.recent()) == 2


@pytest.mark.asyncio
async def test_messages_during_a_turn_are_merged_into_the_next(claw):
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, context, thread: f"answer {len(script.calls)}"
    fake.inject_text("first")
    await asyncio.sleep(0.4)
    fake.inject_text("second")
    fake.inject_text("third")
    out = await _sent(fake, 0, count = 2, timeout = 15)
    assert _texts(out) == ["answer 1", "answer 2"]
    second_turn = script.calls[1]["messages"]
    assert second_turn[-2] == {"role": "assistant", "content": "answer 1"}
    assert "second" in second_turn[-1]["content"] and "third" in second_turn[-1]["content"]
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    thread = store.get_state(conversation.THREAD_STATE_KEY)
    branch = _shown_branch(studio_db.list_chat_messages(thread))
    assert [m["role"] for m in branch] == ["user", "assistant", "user", "user", "assistant"]


@pytest.mark.asyncio
async def test_transient_failure_is_retried(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (0.1, 0.1))
    attempts = []

    def reply(messages, context, thread):
        attempts.append(1)
        return TurnFailed("connection", "reset") if len(attempts) < 2 else "recovered"

    script.reply = reply
    fake.inject_text("hello")
    out = await _sent(fake, 0)
    assert _texts(out) == ["recovered"]


@pytest.mark.asyncio
async def test_stop_ends_a_retry_wait(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (60,))
    script.reply = lambda messages, context, thread: TurnFailed("connection", "reset")
    fake.inject_text("hello")
    deadline = time.time() + 10
    while time.time() < deadline and not script.calls:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.3)
    fake.inject_text("/stop")
    out = await _sent(fake, 0, timeout = 5)
    assert _texts(out) == ["[claw] Stopped."]


@pytest.mark.asyncio
async def test_a_model_kept_alongside_answers_once_selected(claw, monkeypatch):
    """Turns name the configured model while Studio holds it, else leave it to what is loaded."""
    from core.scheduled_tasks import scheduler

    service, script, fake = claw
    held = {"org/b-GGUF:Q4_K_M"}
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda model: model in held)
    service.config["model"] = "org/b-GGUF:Q4_K_M"
    fake.inject_text("hello")
    await _sent(fake, 0)
    assert script.calls[-1]["model"] == "org/b-GGUF:Q4_K_M"
    held.clear()
    seq = len(fake.sent)
    fake.inject_text("again")
    await _sent(fake, seq)
    assert script.calls[-1]["model"] is None


@pytest.mark.asyncio
async def test_the_model_state_is_that_of_the_model_turns_name(monkeypatch):
    """Readiness, window and vision come from the slot serving the configured model."""
    import routes.inference as inference_routes
    from core.scheduled_tasks import scheduler

    asked = []

    async def status(current_subject, via_api_key, model):
        asked.append(model)
        if model == "org/b-GGUF:Q4_K_M":
            return {"active_model": "org/b-GGUF", "context_length": 65536, "is_vision": True}
        return {"active_model": None, "context_length": None, "is_vision": False}

    monkeypatch.setattr(inference_routes, "inference_status", status)
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda model: model == "org/b-GGUF:Q4_K_M")
    service = claw_service.ClawService(None)
    service.config = {"model": "org/b-GGUF:Q4_K_M"}
    state = await service.models.model_state()
    assert state["ready"] and state["vision"] and state["context"] == 65536
    service.config = {"model": "org/c-GGUF:Q4_K_M"}
    assert not (await service.models.model_state())["ready"]
    assert asked == ["org/b-GGUF:Q4_K_M", None]


@pytest.mark.asyncio
async def test_a_failed_download_is_reported_after_the_outage(claw, monkeypatch, tmp_path):
    """A download failure notice outlives the outage that caused it."""
    from PIL import Image

    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    real_send = service.telegram.client.send_plain

    async def unreachable(*args, **kwargs):
        raise TelegramError("getFile", 0, "network error: unreachable")

    monkeypatch.setattr(service.telegram.client, "download_bytes", unreachable)
    monkeypatch.setattr(service.telegram.client, "send_plain", unreachable)
    picture = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), (0, 0, 0)).save(picture)
    fake.inject_photo(str(picture))
    deadline = time.time() + 10
    while time.time() < deadline and not store.outbox_count():
        await asyncio.sleep(0.05)
    assert store.outbox_count() == 1 and script.calls == []
    monkeypatch.setattr(service.telegram.client, "send_plain", real_send)
    service.delivery.wake()
    out = await _sent(fake, 0)
    notice = _texts(out)[0]
    assert notice.startswith("[claw] Could not download a file:") and "network error" in notice


@pytest.mark.asyncio
async def test_permanent_failure_retries_once_with_text_only_history(claw):
    service, script, fake = claw
    seen = []

    def reply(messages, context, thread):
        seen.append(any(m.get("role") == "tool" for m in messages))
        return TurnFailed("failed", "template error") if len(seen) == 1 else "fine"

    script.reply = reply
    fake.inject_text("hello")
    out = await _sent(fake, 0)
    assert _texts(out) == ["fine"] and len(seen) == 2


@pytest.mark.asyncio
async def test_permanent_failure_notice_then_retry(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: TurnFailed("failed", "template error")
    fake.inject_text("hello")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Could not answer (failed): template error")
    assert out[0].get("parse_mode") is None
    await _wait_sent_all()  # the notice leaves the outbox just after Telegram has it
    script.reply = lambda messages, context, thread: "second try works"
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq, count = 2)
    assert _texts(out) == ["Retrying 1 failed message(s).", "second try works"]


@pytest.mark.asyncio
async def test_stop_cancels_the_turn(claw):
    service, script, fake = claw
    script.delay = 30
    fake.inject_text("write an essay")
    await asyncio.sleep(0.5)
    fake.inject_text("/stop")
    out = await _sent(fake, 0)
    assert _texts(out) == ["[claw] Stopped."]


@pytest.mark.asyncio
async def test_send_file_goes_out_after_the_text(claw):
    service, script, fake = claw
    from PIL import Image

    def reply(messages, context, thread):
        path = Path(context.workspace) / "out" / "plot.png"
        image = Image.new("RGB", (32, 32), (0, 0, 0))
        image.putpixel((3, 3), (255, 255, 255))
        image.save(path)
        assert tools.execute(
            "send_file", {"path": "out/plot.png", "caption": "the plot"}
        ).startswith("Queued")
        return "Here it is."

    script.reply = reply
    fake.inject_text("plot something")
    out = await _sent(fake, 0, count = 2)
    assert [m["method"] for m in out] == ["sendMessage", "sendPhoto"]
    assert out[1]["caption"] == "the plot"


@pytest.mark.asyncio
async def test_image_from_the_owner_is_saved_and_described(claw, tmp_path):
    service, script, fake = claw
    from PIL import Image

    photo = tmp_path / "in.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(photo)
    fake.inject_photo(str(photo), caption = "what is this?")
    await _sent(fake, 0)
    last = script.calls[0]["messages"][-1]["content"]
    assert "what is this?" in last and "[Image received, saved as inbox/" in last
    saved = list((Path(workspace.workspace_dir()) / "inbox").rglob("*"))
    assert any(path.is_file() for path in saved)


def _run_job(service, slug: str) -> None:
    job = store.get_job(slug)
    store.update_job(job["id"], nextRunAt = store.now_ms() - 1)
    service.runner.wake.set()


async def _job_finished(
    service,
    slug: str,
    count: int,
    timeout: float = 15,
) -> list[dict]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        finished = [
            e
            for e in service.events.recent()
            if e["type"] == "job_run" and e.get("job") == slug and e.get("phase") == "finished"
        ]
        if len(finished) >= count:
            return finished
        await asyncio.sleep(0.05)
    return finished


@pytest.mark.asyncio
async def test_job_on_finding_policy_and_repeats(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {"action": "add", "name": "price-watch", "schedule": "every 1h", "goal": "search"},
        "Europe/Berlin",
    )
    outcomes = iter(
        [
            {"notify": False, "message": "", "state": "up to 2e6"},
            {"notify": True, "message": "The price crossed 100!", "state": "found"},
            {"notify": True, "message": "The price crossed 100!", "state": "found again"},
        ]
    )

    def reply(messages, context, thread):
        assert context.kind == "job" and "GOAL:\nsearch" in messages[-1]["content"]
        tools.execute("job_done", next(outcomes))
        return "run done"

    script.reply = reply
    _run_job(service, "price-watch")
    await _job_finished(service, "price-watch", 1)
    assert [m for m in fake.sent if m["method"] != "sendChatAction"] == []
    assert workspace.read_job_state("price-watch") == "up to 2e6"
    _run_job(service, "price-watch")
    out = await _sent(fake, 0)
    assert "<b>price-watch</b>" in out[0]["text"] and "The price crossed 100!" in out[0]["text"]
    seq = len(fake.sent)
    _run_job(service, "price-watch")
    finished = await _job_finished(service, "price-watch", 3)
    assert finished[-1]["outcome"] == "finding-repeat" and not finished[-1]["delivered"]
    assert [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"] == []
    assert all(call["kind"] == "job" for call in script.calls)
    assert "job" not in [name for name in (script.calls[0]["tools"]["enabled_tools"])]


@pytest.mark.asyncio
async def test_job_without_job_done_is_nudged_then_unreported(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {
            "action": "add",
            "name": "silent",
            "schedule": "every 2h",
            "goal": "x",
            "deliver": "on_finding",
        },
        "UTC",
    )
    script.reply = lambda messages, context, thread: "I did things."
    _run_job(service, "silent")
    finished = await _job_finished(service, "silent", 1)
    assert finished[-1]["outcome"] == "unreported" and not finished[-1]["delivered"]
    assert (
        len(script.calls) == 2
        and "You did not call job_done" in script.calls[1]["messages"][-1]["content"]
    )


@pytest.mark.asyncio
async def test_the_nudge_sees_what_the_run_found(claw):
    """The nudge replays the run's tool calls and results, so its report rests on them."""
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage({"action": "add", "name": "probe", "schedule": "every 2h", "goal": "x"}, "UTC")
    script.steps = [
        {"type": "text", "text": "Checking the disk."},
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "terminal",
            "args": {"command": "df -h ."},
            "result": "12G free",
        },
    ]
    script.reply = lambda messages, context, thread: "Done."
    _run_job(service, "probe")
    await _job_finished(service, "probe", 1)
    nudge = script.calls[1]
    assert [m["role"] for m in nudge["messages"][2:]] == ["assistant", "tool", "assistant", "user"]
    assert nudge["messages"][3]["content"] == "12G free" and nudge["extra"]["studio_tool_history"]


@pytest.mark.asyncio
async def test_the_nudge_gets_what_is_left_of_the_run_limit(claw, monkeypatch):
    """One limit per run: the nudge to call job_done does not get a fresh one."""
    service, script, fake = claw
    from core.claw import jobs
    from core.claw import runner as service_mod

    jobs.manage(
        {"action": "add", "name": "quick", "schedule": "every 2h", "goal": "x", "max_minutes": 1},
        "UTC",
    )
    script.reply = lambda messages, context, thread: "I did things."
    script.delay = 1.0
    _run_job(service, "quick")
    await _job_finished(service, "quick", 1)
    first, nudge = script.calls
    assert first["timeout"] == pytest.approx(60, abs = 0.5)
    assert nudge["timeout"] <= 59.5

    # With no time left the nudge is not started, and the run ends unreported.
    def spends_the_run(messages, context, thread):
        monkeypatch.setattr(service_mod, "MIN_NUDGE_S", 120.0)  # less is left than a nudge needs
        return "I did things."

    script.reply = spends_the_run
    script.delay = 0.0
    script.calls.clear()
    _run_job(service, "quick")
    finished = await _job_finished(service, "quick", 2)
    assert len(script.calls) == 1 and finished[-1]["outcome"] == "unreported"


@pytest.mark.asyncio
async def test_job_failure_notice_once_then_recovered(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {
            "action": "add",
            "name": "digest",
            "schedule": "daily 09:00",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )
    script.reply = lambda messages, context, thread: TurnFailed(
        "timeout", "No answer within 900 s."
    )
    _run_job(service, "digest")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Job digest failed (timeout)")
    seq = len(fake.sent)
    _run_job(service, "digest")
    await _job_finished(service, "digest", 2)
    assert [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"] == []

    def ok(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "Here is the news.", "state": "s"})
        return "done"

    script.reply = ok
    seq = len(fake.sent)
    _run_job(service, "digest")
    out = await _sent(fake, seq, count = 2)
    texts = _texts(out)
    assert texts[0] == "[claw] Job digest is working again." and "Here is the news." in texts[1]


@pytest.mark.asyncio
async def test_a_job_paused_during_its_run_gets_no_working_again(claw):
    """The owner pauses a failing job while it runs: the pause says the run goes on, and its
    success after the pause sends no "working again"."""
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {"action": "add", "name": "night", "schedule": "every 20m", "goal": "x"},
        "UTC",
    )
    store.update_job(store.get_job("night")["id"], consecutiveFailures = 3)
    paused = []

    def pause_then_finish(messages, context, thread):
        paused.append(jobs.manage({"action": "pause", "name": "night"}, "UTC"))
        tools.execute("job_done", {"notify": False, "message": "", "state": "s"})
        return "done"

    script.reply = pause_then_finish
    _run_job(service, "night")
    finished = await _job_finished(service, "night", 1)
    assert "paused" in paused[0] and "current run keeps going" in paused[0]
    assert finished[-1]["status"] == "succeeded"
    await asyncio.sleep(0.5)
    assert [m for m in fake.sent if m["method"] != "sendChatAction"] == []
    job = store.get_job("night")
    assert not job["enabled"] and job["consecutiveFailures"] == 0


@pytest.mark.asyncio
async def test_error_text_without_job_done_is_a_failure(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {
            "action": "add",
            "name": "flaky",
            "schedule": "every 1h",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )
    script.reply = lambda messages, context, thread: "503 Loading model"
    _run_job(service, "flaky")
    finished = await _job_finished(service, "flaky", 1)
    assert finished[-1]["status"] == "failed" and finished[-1]["delivered"] is False
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Job flaky failed (error_reply)")


@pytest.mark.asyncio
async def test_slash_commands(claw):
    service, script, fake = claw
    fake.inject_text("/jobs")
    out = await _sent(fake, 0)
    assert out[0]["text"] == "No jobs yet."
    seq = len(fake.sent)
    fake.inject_text("/run ghost")
    out = await _sent(fake, seq)
    assert "No job named 'ghost'" in out[0]["text"]
    seq = len(fake.sent)
    fake.inject_text("/bogus")
    out = await _sent(fake, seq)
    assert out[0]["text"].startswith("Unknown command /bogus")
    assert script.calls == []


@pytest.mark.asyncio
async def test_status_is_formatted_for_the_phone(claw):
    service, script, fake = claw
    fake.inject_text("/status")
    out = await _sent(fake, 0)
    assert out[0]["parse_mode"] == "HTML"
    text = out[0]["text"]
    assert text.startswith("<b>Ready</b> · 33k context\nfake-model")
    assert "<b>Tools</b> sandboxed" in text and "<b>Heartbeat</b> off" in text
    assert text.index("<b>Tools</b>") < text.index("No jobs yet.") < text.index("<b>Workspace</b>")


@pytest.mark.asyncio
async def test_heartbeat_without_tasks_never_calls_the_model(claw):
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("Heartbeat is on")
    job = store.get_job("heartbeat")
    assert job["kind"] == "heartbeat" and job["enabled"]
    _run_job(service, "heartbeat")
    await asyncio.sleep(1.0)
    assert script.calls == []
    workspace.heartbeat_add("Check the render")

    def reply(messages, context, thread):
        assert context.kind == "heartbeat" and "- Check the render" in messages[-1]["content"]
        tools.execute("heartbeat", {"action": "done", "task": "render"})
        tools.execute("job_done", {"notify": True, "message": "The render finished."})
        return "ok"

    script.reply = reply
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    out = await _sent(fake, seq)
    assert _texts(out) == ["The render finished."]
    assert workspace.heartbeat_tasks() == []


@pytest.mark.asyncio
async def test_a_heartbeat_paused_by_failures_stays_paused_until_turned_on(claw):
    """A failure pause survives a restart, and /heartbeat on starts the failure count again."""
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    workspace.heartbeat_add("Check the render")
    job = store.get_job("heartbeat")
    store.update_job(job["id"], consecutiveFailures = 4)
    script.reply = lambda messages, context, thread: TurnFailed("timeout", "No answer.")
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    out = await _sent(fake, seq)
    assert "paused. /heartbeat on to try again" in out[0]["text"]
    assert not claw_config.load_config()["heartbeat"]["enabled"]
    service.runner.sync_heartbeat()  # as at the next start
    assert not store.get_job("heartbeat")["enabled"]
    seq = len(fake.sent)
    fake.inject_text("/heartbeat on")
    await _sent(fake, seq)
    job = store.get_job("heartbeat")
    assert job["enabled"] and job["consecutiveFailures"] == 0


@pytest.mark.asyncio
async def test_a_new_heartbeat_cadence_counts_from_its_next_run(claw):
    """every_minutes changed in claw.json: the run after the next one is a full new interval
    later, not on the old cadence's anchor."""
    service, script, fake = claw
    from core.claw.runner import _following_run

    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    job = store.get_job("heartbeat")
    store.update_job(job["id"], anchorAt = job["nextRunAt"] + 20 * 60_000)  # an old 30 min cadence
    service.config["heartbeat"]["every_minutes"] = 60
    service.runner.sync_heartbeat()
    job = store.get_job("heartbeat")
    assert job["anchorAt"] == job["nextRunAt"]
    assert _following_run(job) - job["nextRunAt"] == 60 * 60_000


@pytest.mark.asyncio
async def test_turning_the_heartbeat_on_again_waits_one_interval(claw):
    """2026-12-17: /heartbeat on kept the next run from before it was turned off, so it ran at
    once, and the run after it, on the old cadence, came 11 s later."""
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    workspace.heartbeat_add("Check the render")
    seq = len(fake.sent)
    fake.inject_text("/heartbeat off")
    await _sent(fake, seq)
    # Off long enough for its next run to pass, 11 s before a slot of the old cadence.
    job = store.get_job("heartbeat")
    now = store.now_ms()
    store.update_job(job["id"], nextRunAt = now - 60_000, anchorAt = now - 30 * 60_000 + 11_000)
    seq = len(fake.sent)
    fake.inject_text("/heartbeat on")
    await _sent(fake, seq)
    job = store.get_job("heartbeat")
    assert job["nextRunAt"] - now >= 30 * 60_000 and job["anchorAt"] == job["nextRunAt"]
    await asyncio.sleep(0.5)
    assert store.recent_runs(job["id"], 1) == [] and script.calls == []


@pytest.mark.asyncio
async def test_the_heartbeat_reads_back_the_state_it_saved(claw):
    """job_done saved the heartbeat's state in jobs/heartbeat/STATE.md, and no run read it."""
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    workspace.heartbeat_add("Tell me when the render passes 50%")
    briefs = []

    def reply(messages, context, thread):
        briefs.append(messages[-1]["content"])
        tools.execute("job_done", {"notify": False, "message": "", "state": "Render at 40%."})
        return "ok"

    script.reply = reply
    _run_job(service, "heartbeat")
    await _job_finished(service, "heartbeat", 1)
    _run_job(service, "heartbeat")
    await _job_finished(service, "heartbeat", 2)
    assert "PREVIOUS STATE:\nFirst check, no state yet." in briefs[0]
    assert "PREVIOUS STATE:\nRender at 40%." in briefs[1]


@pytest.mark.asyncio
async def test_timeout_does_not_kill_the_lane(claw):
    """2026-12-12: a timed-out turn left its event set, the retry hit Studio's gate with it, and
    the CancelledError ended the chat lane; nothing was answered after that."""
    service, script, fake = claw
    attempts = []

    def reply(messages, context, thread):
        attempts.append(1)
        return TurnFailed("timeout", "No answer within 1800 s.") if len(attempts) == 1 else "alive"

    script.reply = reply
    fake.inject_text("research something huge")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Could not answer (timeout)")
    assert len(attempts) == 1  # a timeout is not retried with text-only history
    seq = len(fake.sent)
    fake.inject_text("are you there?")
    out = await _sent(fake, seq)
    assert _texts(out) == ["alive"]
    assert script.calls[0]["cancel"] is not script.calls[1]["cancel"]


@pytest.mark.asyncio
async def test_cancelled_error_from_below_keeps_the_lane(claw):
    service, script, fake = claw
    calls = []

    def reply(messages, context, thread):
        calls.append(1)
        return asyncio.CancelledError() if len(calls) == 1 else "still here"

    script.reply = reply
    fake.inject_text("first")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] The reply was interrupted")
    seq = len(fake.sent)
    fake.inject_text("second")
    out = await _sent(fake, seq)
    assert _texts(out) == ["still here"]


@pytest.mark.asyncio
async def test_mid_turn_message_is_acknowledged_once_and_status_shows_work(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(lane, "ACK_AFTER_S", 0.2)
    script.delay = 2.0
    script.reply = lambda messages, context, thread: "done"
    fake.inject_text("long task")
    await asyncio.sleep(0.6)
    fake.inject_text("taking a while?")
    fake.inject_text("/status")
    fake.inject_text("hello?")
    out = await _sent(fake, 0, count = 4, timeout = 15)
    texts = _texts(out)
    assert sum(t.startswith("[claw] Got it.") for t in texts) == 1
    assert any("Working on a reply for under a minute" in t for t in texts)
    assert texts.count("done") == 2


@pytest.mark.asyncio
async def test_a_cut_reply_says_so(claw):
    service, script, fake = claw
    script.finish_reason = "length"
    script.reply = lambda messages, context, thread: "partial answer"
    fake.inject_text("write forever")
    out = await _sent(fake, 0)
    assert "cut off" in out[0]["text"]


@pytest.mark.asyncio
async def test_a_new_owner_gets_a_new_thread(claw):
    service, script, fake = claw
    fake.inject_text("hi")
    await _sent(fake, 0)
    first = store.get_state(conversation.THREAD_STATE_KEY)
    store.set_state(conversation.THREAD_OWNER_KEY, 424242)
    seq = len(fake.sent)
    fake.inject_text("hi again")
    await _sent(fake, seq)
    assert store.get_state(conversation.THREAD_STATE_KEY) != first
    history = script.calls[-1]["messages"][1:]
    assert len(history) == 1 and history[0]["content"].endswith("hi again")


@pytest.mark.asyncio
async def test_context_counts_like_the_ui_and_falls_back(claw, monkeypatch):
    """/context asks Studio's own count route (which answers with a JSONResponse, as the UI
    receives it), with the claw's tools active; when Studio cannot count, the last reply's usage."""
    from fastapi import HTTPException
    from starlette.responses import JSONResponse

    import routes.inference as inference_routes

    service, script, fake = claw
    fake.inject_text("hi")
    await _sent(fake, 0)
    while service.lane.turn_active:
        await asyncio.sleep(0.05)
    counted = []

    async def count(
        payload,
        current_subject = None,
        request = None,
        via_api_key = False,
    ):
        counted.append((payload, [t["function"]["name"] for t in tools.offered()]))
        breakdown = {"system": 3100, "tools": 6200, "messages": 14156, "tool_names": ["a", "b"]}
        return JSONResponse(content = {"input_tokens": 23456, "breakdown": breakdown})

    monkeypatch.setattr(inference_routes, "chat_count_tokens", count)
    seq = len(fake.sent)
    fake.inject_text("/context")
    text = (await _sent(fake, seq))[0]["text"]
    assert text.startswith("Context: 23.5k of 32.8k tokens (71%)")
    assert "Tool definitions: 6.2k (2 tools)" in text
    assert "Conversation: 14.2k (2 messages since /new)" in text
    payload, offered = counted[-1]
    assert payload.breakdown and payload.messages[0].role == "system" and payload.enabled_tools
    # Counted as the turn sends it, so a compacted conversation counts what the model sees.
    assert payload.context_overflow == "truncate_oldest" and payload.thread_id
    assert "send_file" in offered

    async def refused(
        payload,
        current_subject = None,
        request = None,
        via_api_key = False,
    ):
        raise HTTPException(503, "Cannot count tokens for messages containing images.")

    monkeypatch.setattr(inference_routes, "chat_count_tokens", refused)
    seq = len(fake.sent)
    fake.inject_text("/context")
    text = (await _sent(fake, seq))[0]["text"]
    assert text.startswith("Context after the last reply:")
    assert (
        "Studio could not count it now: Cannot count tokens for messages containing images" in text
    )


@pytest.mark.asyncio
async def test_undelivered_reply_is_kept_and_resent_without_rerunning(claw, monkeypatch):
    """A reply Telegram did not take is not lost and does not run the model again."""
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: "the answer"
    fake.fail_next["sendMessage"] = 20  # beyond the client's own retries
    fake.inject_text("question")

    outbox = await _wait_queued(service)
    assert [row["steps"] for row in outbox] == [[{"html": "the answer"}]]
    assert await _wait_status(["done"]) == ["done"]
    fake.fail_next["sendMessage"] = 0
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq, count = 2)
    texts = _texts(out)
    assert "the answer" in texts and "Resending 1 undelivered message(s)." in texts
    assert len(script.calls) == 1  # delivered from the saved reply, not generated again
    await _wait_sent_all()


@pytest.mark.asyncio
async def test_a_scheduled_run_queued_before_a_pause_does_not_start(claw):
    """More jobs due than slots leaves runs queued; pausing one of those jobs stops its run."""
    import uuid as _uuid

    service, script, fake = claw
    from core.claw import jobs

    jobs.manage({"action": "add", "name": "digest", "schedule": "every 1h", "goal": "g"}, "UTC")
    jobs.manage({"action": "pause", "name": "digest"}, "UTC")
    with store.connect() as conn:
        conn.execute(
            "INSERT INTO claw_job_runs (id, job_id, source, status, created_at)"
            " VALUES (?, ?, 'schedule', 'queued', ?)",
            (str(_uuid.uuid4()), store.get_job("digest")["id"], store.now_ms()),
        )
    job_id = store.get_job("digest")["id"]
    service.runner.wake.set()
    deadline = time.time() + 10
    while time.time() < deadline and store.queued_runs():
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.5)
    assert store.recent_runs(job_id, 5) == [] and script.calls == []


@pytest.mark.asyncio
async def test_manual_run_of_a_paused_job_runs_and_keeps_it_paused(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage(
        {
            "action": "add",
            "name": "digest",
            "schedule": "daily 09:00",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )
    jobs.manage({"action": "pause", "name": "digest"}, "UTC")

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "Here is the news."})
        return "done"

    script.reply = reply
    fake.inject_text("/run digest")
    out = await _sent(fake, 0, count = 2, timeout = 20)
    texts = _texts(out)
    assert any("will run now" in t and "stays paused" in t for t in texts)
    assert any("Here is the news." in t for t in texts)
    assert not store.get_job("digest")["enabled"]


async def _wait_queued(service, timeout: float = 30.0) -> list[dict]:
    """Until a send attempt has given up and left the message in the outbox."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        outbox = store.pending_outbox()
        if outbox and service.last_error:
            return outbox
        await asyncio.sleep(0.05)
    return store.pending_outbox()


async def _wait_sent_all(timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and store.outbox_count():
        await asyncio.sleep(0.05)
    assert store.outbox_count() == 0


async def _wait_status(want: list[str], timeout: float = 20.0) -> list[str]:
    def statuses():
        with store.connect() as conn:
            query = "SELECT status FROM claw_inbound ORDER BY created_at"
            return [r["status"] for r in conn.execute(query)]

    deadline = time.time() + timeout
    while time.time() < deadline and statuses() != want:
        await asyncio.sleep(0.1)
    return statuses()


@pytest.mark.asyncio
async def test_a_turn_cut_by_shutdown_stays_for_the_next_start(claw):
    """Before Python 3.11 a shutdown can arrive as a cancelled turn; it is not /stop."""
    service, script, fake = claw

    def reply(messages, context, thread):
        service.running = False  # stop() has begun
        return TurnFailed("cancelled")

    script.reply = reply
    fake.inject_text("question")
    assert await _wait_status(["running"]) == ["running"]
    await asyncio.sleep(0.3)
    assert await _wait_status(["running"]) == ["running"]
    assert not [m for m in fake.sent if m["method"] != "sendChatAction"]
    service.running = True  # let the fixture stop it for real
    await service.stop()
    assert store.requeue_running() == 1


@pytest.mark.asyncio
async def test_failed_second_chunk_does_not_repeat_the_first(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    long_reply = "\n\n".join(f"Paragraph {i}: " + "word " * 300 for i in range(6))
    script.reply = lambda messages, context, thread: long_reply
    real = service.telegram.client.send_html_chunk
    calls = {"n": 0}

    async def flaky(chat_id, chunk):
        calls["n"] += 1
        if calls["n"] == 2:
            raise TelegramError("sendMessage", 502, "Bad Gateway")
        return await real(chat_id, chunk)

    monkeypatch.setattr(service.telegram.client, "send_html_chunk", flaky)
    fake.inject_text("a long answer please")
    entry = (await _wait_queued(service))[0]
    assert entry["sent"] == 1 and len(entry["steps"]) >= 2
    service.delivery.wake()
    await _wait_sent_all()
    text = "".join(_texts(fake.sent))
    for i in range(6):
        assert text.count(f"Paragraph {i}:") == 1
    assert len(script.calls) == 1


@pytest.mark.asyncio
async def test_queued_reply_is_not_sent_after_re_pairing(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: "for the first owner"
    fake.fail_next["sendMessage"] = 20
    fake.inject_text("question")
    await _wait_queued(service)
    fake.fail_next["sendMessage"] = 0
    service.config["telegram"]["owner_chat_id"] = OWNER_ID + 1  # paired with someone else since
    service.delivery.wake()
    await _wait_sent_all()
    assert "for the first owner" not in _texts(fake.sent)


@pytest.mark.asyncio
async def test_model_switch_waits_for_the_load_result(claw, monkeypatch):
    """A load slower than Studio's proxy padding still reports its real outcome."""
    from fastapi import HTTPException

    import routes.inference as inference_routes

    service, script, fake = claw
    monkeypatch.setattr(inference_routes, "_TUNNEL_KEEPALIVE_AFTER_S", 0.01)

    async def slow_failure(request, fastapi_request, subject, **kwargs):
        await asyncio.sleep(0.3)
        raise HTTPException(status_code = 500, detail = "out of memory while loading")

    monkeypatch.setattr(inference_routes, "load_model_gated", slow_failure)
    before = service.config.get("model")
    ok, error = await service.models.load_model("unsloth/other-GGUF:Q4_K_M")
    assert not ok and "out of memory" in error
    assert service.config.get("model") == before


@pytest.mark.asyncio
async def test_a_windows_model_path_loads_whole(claw, monkeypatch):
    import routes.inference as inference_routes

    service, script, fake = claw
    loads = []

    async def load(request, fastapi_request, subject, **kwargs):
        loads.append((request.model_path, request.gguf_variant))

    monkeypatch.setattr(inference_routes, "load_model_gated", load)
    assert (await service.models.load_model("C:\\models\\qwen.gguf"))[0]
    assert (await service.models.load_model("unsloth/other-GGUF:Q4_K_M"))[0]
    assert loads == [("C:\\models\\qwen.gguf", None), ("unsloth/other-GGUF", "Q4_K_M")]


def _last_user_text(messages) -> str:
    content = next(m for m in reversed(messages) if m["role"] == "user")["content"]
    return content if isinstance(content, str) else str(content)


@pytest.mark.asyncio
async def test_restart_answers_a_question_queued_behind_a_waiting_reply(claw, monkeypatch):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: (
        "second answer" if "second" in _last_user_text(messages) else "first answer"
    )
    blocked = asyncio.Event()

    async def hang(chat_id, chunk):
        blocked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(service.telegram.client, "send_html_chunk", hang)
    fake.inject_text("first question")
    await asyncio.wait_for(blocked.wait(), 20)
    fake.inject_text("second question")
    await _wait_inbound(2)
    await service.stop()
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0, timeout = 40, predicate = lambda o: "second answer" in _texts(o))
    texts = _texts(out)
    assert texts.count("first answer") == 1 and texts.count("second answer") == 1
    assert len(script.calls) == 2
    assert await _wait_status(["done", "done"]) == ["done", "done"]


@pytest.mark.asyncio
async def test_one_off_job_interrupted_by_a_restart_still_runs(claw):
    from core.claw import jobs

    service, script, fake = claw
    jobs.manage(
        {
            "action": "add",
            "name": "stretch",
            "schedule": "every 1h",
            "goal": "remind me to stretch",
            "deliver": "always",
        },
        "UTC",
    )
    job = store.get_job("stretch")
    store.update_job(job["id"], schedule = {"kind": "once", "at": 0}, nextRunAt = store.now_ms() - 1)

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "Time to stretch."})
        return "done"

    script.reply = reply
    script.delay = 30  # the first attempt is still running when the claw stops
    service.runner.wake.set()
    deadline = time.time() + 20
    while time.time() < deadline and not script.calls:
        await asyncio.sleep(0.05)
    assert script.calls and store.get_job("stretch")["nextRunAt"] is None
    await service.stop()
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(
        fake, 0, timeout = 30, predicate = lambda o: any("stretch" in t for t in _texts(o))
    )
    assert any("Time to stretch." in t for t in _texts(out))
    assert store.recent_runs(job["id"], 1)[0]["delivered"] is True


@pytest.mark.asyncio
async def test_a_long_caption_goes_out_before_its_file(claw):
    service, script, fake = claw
    caption = "A long caption. " * 120  # past Telegram's 1024-character caption limit

    def reply(messages, context, thread):
        Path(context.workspace, "out", "notes.txt").write_text("notes")
        tools.execute("send_file", {"path": "out/notes.txt", "caption": caption})
        return "sent"

    script.reply = reply
    fake.inject_text("send the notes")
    out = await _sent(fake, 0, predicate = lambda o: any(m["method"] == "sendDocument" for m in o))
    methods = [m["method"] for m in out]
    assert methods[0] == "sendMessage" and out[0]["text"] == "sent"
    assert "A long caption." in out[1]["text"] and methods[-1] == "sendDocument"
    assert not out[-1].get("caption")


@pytest.mark.asyncio
async def test_stop_ends_background_work(claw):
    service, script, fake = claw
    started = asyncio.Event()

    async def hangs():
        started.set()
        await asyncio.Event().wait()

    service.spawn(hangs(), "claw-test")
    await started.wait()
    (task,) = [t for t in service._background if t.get_name() == "claw-test"]
    await service.stop()
    assert task.cancelled()


@pytest.mark.asyncio
async def test_refused_parts_are_reported_and_the_rest_sent(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw

    def reply(messages, context, thread):
        Path(context.workspace, "out", "big.bin").write_bytes(b"x")
        tools.execute("send_file", {"path": "out/big.bin"})
        return "here it is"

    async def too_big(
        chat_id,
        path,
        caption = "",
    ):
        raise TelegramError("sendDocument", 413, "Request Entity Too Large")

    script.reply = reply
    monkeypatch.setattr(service.telegram.client, "upload_file", too_big)
    fake.inject_text("send it")
    out = await _sent(fake, 0, count = 2)
    texts = _texts(out)
    assert texts[0] == "here it is"
    assert texts[1].startswith("[claw] Telegram refused part of a reply: big.bin")
    await _wait_sent_all()


@pytest.mark.asyncio
async def test_blocked_bot_gets_each_answer_once_after_unblocking(claw, monkeypatch):
    """A blocked bot (403) is about the recipient: answers wait, in order, and go out once
    the owner unblocks it. Nothing is generated again."""
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    real = service.telegram.client.send_html_chunk

    async def blocked(chat_id, chunk):
        raise TelegramError("sendMessage", 403, "Forbidden: bot was blocked by the user")

    monkeypatch.setattr(service.telegram.client, "send_html_chunk", blocked)
    fake.inject_text("question A")
    assert await _wait_status(["done"]) == ["done"]
    fake.inject_text("question B")
    assert await _wait_status(["done", "done"]) == ["done", "done"]
    assert store.outbox_count() == 2
    monkeypatch.setattr(service.telegram.client, "send_html_chunk", real)
    service.delivery.wake()
    await _wait_sent_all()
    texts = [t for t in _texts(fake.sent) if t.startswith("answer to")]
    assert texts == ["answer to A", "answer to B"]
    assert len(script.calls) == 2


@pytest.mark.asyncio
async def test_retry_does_not_answer_an_older_failure_out_of_order(claw):
    """A's turn fails, B is answered, then /retry: answering A now would answer B again."""
    service, script, fake = claw

    def reply(messages, context, thread):
        last = _last_user_text(messages)
        if last.endswith("A"):
            return TurnFailed("failed", "template error")
        return f"answer to {last[-1:]}"

    script.reply = reply
    fake.inject_text("question A")
    assert await _wait_status(["failed"]) == ["failed"]
    fake.inject_text("question B")
    await _sent(fake, 0, timeout = 20, predicate = lambda o: "answer to B" in _texts(o))
    await _wait_sent_all()  # B's answer leaves the outbox just after Telegram has it
    calls = len(script.calls)
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert _texts(out) == ["Nothing to retry."]
    assert len(script.calls) == calls
    assert await _wait_status(["failed", "done"]) == ["failed", "done"]


@pytest.mark.asyncio
async def test_new_conversation_does_not_retry_old_failures(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: TurnFailed("failed", "template error")
    fake.inject_text("question")
    assert await _wait_status(["failed"]) == ["failed"]
    fake.inject_text("/new")
    await _sent(fake, 0, predicate = lambda o: any("fresh conversation" in t for t in _texts(o)))
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert _texts(out) == ["Nothing to retry."]


@pytest.mark.asyncio
async def test_a_second_claw_on_the_same_home_is_refused(claw):
    """Start-up recovery requeues running work, so it must never run while another process
    still owns that work."""
    service, script, fake = claw
    job = store.create_job("r", "R", {"kind": "interval", "minutes": 60}, "UTC", "always", None)
    run = store.request_run(job["id"])
    store.start_run(run["id"], "thread")
    other = claw_service.ClawService(None)
    with pytest.raises(claw_service.ClawConflict):
        await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert store.recent_runs(job["id"], 1)[0]["status"] == "running"  # not requeued under the owner
    assert service.running and not other.running


@pytest.mark.asyncio
async def test_a_failed_start_releases_the_home_lock(claw, monkeypatch):
    service, script, fake = claw
    await service.stop()
    real_prepare = claw_service.ClawService._prepare

    def broken(self):
        raise OSError("out is not a directory")

    monkeypatch.setattr(claw_service.ClawService, "_prepare", broken)
    with pytest.raises(OSError):
        await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert not service.running and service.telegram is None and service._home_lock is None
    monkeypatch.setattr(claw_service.ClawService, "_prepare", real_prepare)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert service.running


def _thread_texts(thread_id: str) -> list[tuple[str, str]]:
    from storage import studio_db
    return [
        (m["role"], " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text"))
        for m in studio_db.list_chat_messages(thread_id)
    ]


@pytest.mark.asyncio
async def test_follow_up_sent_before_new_stays_in_its_conversation(claw):
    """A is being answered; the owner sends B, then /new, then C. B belongs to A's conversation
    and is answered there; C starts the new one on its own. The old conversation's note is
    written once both answers are in."""
    service, script, fake = claw
    script.delay = 1.0
    notes = []

    def reply(messages, context, thread):
        if context is None:
            notes.append(messages[-1]["content"])
            return "Asked A and B."
        return f"answer to {_last_user_text(messages)[-1:]}"

    script.reply = reply
    old_thread = store.get_state(conversation.THREAD_STATE_KEY)
    fake.inject_text("question A")
    deadline = time.time() + 10
    while time.time() < deadline and not service.lane.turn_active:
        await asyncio.sleep(0.05)
    fake.inject_text("follow-up B")
    fake.inject_text("/new")
    fake.inject_text("question C")
    await _sent(fake, 0, timeout = 30, predicate = lambda o: "answer to C" in _texts(o))
    new_thread = store.get_state(conversation.THREAD_STATE_KEY)
    assert new_thread != old_thread
    old = [text for role, text in _thread_texts(old_thread)]
    new = [text for role, text in _thread_texts(new_thread)]
    assert any("follow-up B" in t for t in old) and "answer to B" in old
    assert not any("follow-up B" in t for t in new)
    assert any("question C" in t for t in new) and "answer to C" in new
    c_call = [c for c in script.calls if c["kind"] == "chat"][-1]["messages"]
    assert not any("follow-up B" in str(m.get("content")) for m in c_call)
    deadline = time.time() + 10
    while time.time() < deadline and store.get_state(conversation.PENDING_KEY):
        await asyncio.sleep(0.05)
    assert len(notes) == 1 and "answer to A" in notes[0] and "answer to B" in notes[0]


@pytest.mark.asyncio
async def test_messages_of_a_conversation_deleted_in_studio_are_still_answered(claw):
    """A in progress and B queued, the claw stops, the owner deletes that conversation in
    Studio, the claw starts again: A and B are answered in the current conversation."""
    from storage import studio_db

    service, script, fake = claw
    script.delay = 30  # A is still running when the claw stops
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    thread = store.get_state(conversation.THREAD_STATE_KEY)
    fake.inject_text("question A")
    await _wait_turn(service)
    fake.inject_text("question B")
    await _wait_inbound(2)
    await service.stop()
    studio_db.delete_chat_threads_with_active_runs([thread])
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    await _sent(fake, 0, timeout = 20, predicate = lambda o: "answer to B" in _texts(o))
    assert await _wait_status(["done", "done"]) == ["done", "done"]
    assert store.get_state(conversation.THREAD_STATE_KEY) != thread


async def _wait_turn(service, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and not service.lane.turn_active:
        await asyncio.sleep(0.05)
    assert service.lane.turn_active


async def _wait_inbound(count: int, timeout: float = 10.0) -> None:
    def queued():
        with store.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM claw_inbound").fetchone()[0]

    deadline = time.time() + timeout
    while time.time() < deadline and queued() < count:
        await asyncio.sleep(0.05)
    assert queued() >= count


@pytest.mark.asyncio
async def test_a_crashed_loop_is_restarted(claw, monkeypatch):
    service, script, fake = claw
    real = store.queued_inbound
    failures = [RuntimeError("boom")]

    def flaky(*args):
        if failures:
            raise failures.pop()
        return real(*args)

    monkeypatch.setattr(store, "queued_inbound", flaky)
    service.lane.wake.set()
    fake.inject_text("hello")
    out = await _sent(fake, 0, timeout = 15)
    assert _texts(out) == ["ok"] and not failures
    assert any("chat loop failed" in e["text"] for e in service.events.recent())


@pytest.mark.asyncio
async def test_stopped_mid_turn_is_answered_after_the_restart(claw):
    service, script, fake = claw
    script.delay = 30
    fake.inject_text("question")
    await _wait_turn(service)
    await service.stop()
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0, timeout = 20, predicate = lambda o: "ok" in _texts(o))
    assert _texts(out).count("ok") == 1
    assert await _wait_status(["done"]) == ["done"]


@pytest.mark.asyncio
async def test_a_crash_in_a_turn_or_a_job_is_reported_and_retried(claw, monkeypatch):
    """The owner hears about it, /retry answers once (one Studio message for one question),
    and a crashed job run is finished as failed instead of blocking the job."""
    from core.claw import jobs
    from storage import studio_db

    service, script, fake = claw
    script.reply = lambda messages, context, thread: "the answer"
    real_answer = ChatLane.answer
    failures = [RuntimeError("disk full")]

    async def flaky(self, *args):
        if failures:
            raise failures.pop()
        return await real_answer(self, *args)

    monkeypatch.setattr(ChatLane, "answer", flaky)
    fake.inject_text("make a plot")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Internal error: disk full")
    assert await _wait_status(["failed"]) == ["failed"]
    seq = len(fake.sent)
    fake.inject_text("/retry")
    await _sent(fake, seq, timeout = 20, predicate = lambda o: "the answer" in _texts(o))
    thread = store.get_state(conversation.THREAD_STATE_KEY)
    users = [m for m in studio_db.list_chat_messages(thread) if m["role"] == "user"]
    assert len(users) == 1

    jobs.manage(
        {"action": "add", "name": "q", "schedule": "daily 09:00", "goal": "x", "deliver": "always"},
        "UTC",
    )
    real_wait = JobRunner.wait_model
    failures.append(RuntimeError("disk full"))

    async def flaky_wait(self, *args):
        if failures:
            raise failures.pop()
        return await real_wait(self, *args)

    monkeypatch.setattr(JobRunner, "wait_model", flaky_wait)
    jobs.manage({"action": "run", "name": "q"}, "UTC")
    service.runner.wake.set()
    finished = await _job_finished(service, "q", 1)
    assert finished[-1]["status"] == "failed" and finished[-1]["outcome"] is None
    assert store.request_run(store.get_job("q")["id"])  # not blocked by a stuck run


@pytest.mark.asyncio
async def test_new_writes_one_handoff_note_and_a_compaction_writes_nothing(claw, monkeypatch):
    """Inside a conversation Studio compacts and the claw writes no memory. /new writes one short
    note from where the conversation ended, and never adds facts to MEMORY.md."""
    service, script, fake = claw
    monkeypatch.setattr(conversation, "SUMMARY_TOKENS", 400)  # 800 characters of transcript
    notes = []

    def reply(messages, context, thread):
        if context is None:  # the note request
            notes.append(messages[-1]["content"])
            return "Took notes 0 to 3; nothing is open."
        return "ok"

    script.reply = reply
    memory_file = Path(workspace.workspace_dir()) / workspace.MEMORY_FILE
    before = memory_file.read_text()
    # Every turn reports a compaction Studio started: nothing for the claw to write.
    script.replay = {"contextTruncation": {"fits": True, "checkpoint_started": True}}
    for n in range(4):
        seq = len(fake.sent)
        fake.inject_text(f"note {n}: " + "detail " * 60)
        await _sent(fake, seq)
    await asyncio.sleep(0.3)
    assert notes == [] and not workspace.history_entries()
    seq = len(fake.sent)
    fake.inject_text("/new")
    await _sent(fake, seq)
    deadline = time.time() + 10
    while time.time() < deadline and store.get_state(conversation.PENDING_KEY):
        await asyncio.sleep(0.05)
    assert len(notes) == 1 and "note 3:" in notes[0] and "note 0:" not in notes[0]
    assert workspace.history_entries()[-1].endswith("Took notes 0 to 3; nothing is open.")
    assert memory_file.read_text() == before


@pytest.mark.asyncio
async def test_a_job_that_delivers_always_repeats_its_message(claw):
    """A daily reminder says the same thing every day; only findings are held back as repeats."""
    from core.claw import jobs

    service, script, fake = claw
    jobs.manage(
        {
            "action": "add",
            "name": "pills",
            "schedule": "daily 08:00",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "Time to take your pills."})
        return "done"

    script.reply = reply
    _run_job(service, "pills")
    await _job_finished(service, "pills", 1)
    _run_job(service, "pills")
    finished = await _job_finished(service, "pills", 2)
    assert finished[-1]["outcome"] == "finding" and finished[-1]["delivered"]
    await _wait_sent_all()
    assert sum("Time to take your pills." in t for t in _texts(fake.sent)) == 2


@pytest.mark.asyncio
async def test_an_unloaded_model_comes_back_as_it_was_launched(claw, monkeypatch):
    """A model the claw answered with comes back with the same load settings: Studio's own record
    after an idle unload, else the launch the claw kept. Another model loads by name."""
    import core.inference.llama_keepwarm as keepwarm
    import routes.inference as inference_routes

    service, script, fake = claw
    service.config["model"] = "org/model-GGUF:Q4_K_M"
    loaded = {"now": True}
    identity = ("org/model-GGUF", "Q4_K_M", "org/model-GGUF")
    launch = {"kwargs": {"context_length": 65536, "llama_extra_args": ["-ctk", "q8_0"]}}
    stash, restores, by_name = [], [], []

    async def state(self):
        return {
            "ready": loaded["now"],
            "loading": False,
            "model": None,
            "context": 65536,
            "vision": False,
        }

    async def reload_only(requested, request, subject):
        restores.append((requested, list(stash)))
        loaded["now"] = True

    async def load_by_name(self, model):
        by_name.append(model)
        loaded["now"] = True
        return True, ""

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    monkeypatch.setattr(ModelKeeper, "load_model", load_by_name)
    monkeypatch.setattr(keepwarm, "loaded_identity", lambda: identity if loaded["now"] else None)
    monkeypatch.setattr(
        keepwarm, "launch_to_replay", lambda backend = None: launch if loaded["now"] else None
    )
    monkeypatch.setattr(
        keepwarm, "get_last_unloaded_model", lambda: stash[-1][0] if stash else None
    )
    monkeypatch.setattr(
        keepwarm, "stash_for_reload", lambda ident, intent = None: stash.append((ident, intent))
    )
    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", reload_only)

    async def turn(text):
        seq = len(fake.sent)
        fake.inject_text(text)
        return await _sent(fake, seq, predicate = lambda out: "ok" in _texts(out), timeout = 30)

    await turn("first")
    loaded["now"] = False  # unloaded by hand: Studio keeps no record
    await turn("second")
    assert restores == [(inference_routes._RELOAD_ONLY_MODEL, [(identity, launch)])] and not by_name
    loaded["now"], stash[:] = False, []
    service.config["model"] = "org/other-GGUF:Q8_0"
    await turn("third")
    assert by_name == ["org/other-GGUF:Q8_0"] and len(restores) == 1


@pytest.mark.asyncio
async def test_a_model_unloaded_before_the_first_turn_comes_back_as_launched(claw, monkeypatch):
    """A model unloaded by hand before the first turn comes back with its launch settings."""
    import core.inference.llama_keepwarm as keepwarm
    import routes.inference as inference_routes

    service, script, fake = claw
    loaded = {"now": True}
    identity = ("org/model-GGUF", "Q4_K_M", "org/model-GGUF")
    launch = {"kwargs": {"context_length": 65536, "llama_extra_args": ["-ctk", "q8_0"]}}
    stash, restores, by_name = [], [], []

    async def state(self):
        return {
            "ready": loaded["now"],
            "loading": False,
            "model": None,
            "context": 65536,
            "vision": False,
        }

    async def reload_only(requested, request, subject):
        restores.append((requested, list(stash)))
        loaded["now"] = True

    async def load_by_name(self, model):
        by_name.append(model)
        loaded["now"] = True
        return True, ""

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    monkeypatch.setattr(ModelKeeper, "load_model", load_by_name)
    monkeypatch.setattr(keepwarm, "loaded_identity", lambda: identity if loaded["now"] else None)
    monkeypatch.setattr(
        keepwarm, "launch_to_replay", lambda backend = None: launch if loaded["now"] else None
    )
    monkeypatch.setattr(
        keepwarm, "get_last_unloaded_model", lambda: stash[-1][0] if stash else None
    )
    monkeypatch.setattr(
        keepwarm, "stash_for_reload", lambda ident, intent = None: stash.append((ident, intent))
    )
    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", reload_only)
    await service.stop()
    service.models.launch = None
    await service.start(
        lease_id = str(uuid.uuid4()), owner_subject = "unsloth", model = "org/model-GGUF:Q4_K_M"
    )
    loaded["now"] = False  # unloaded by hand: Studio keeps no record
    fake.inject_text("first")
    await _sent(fake, 0, predicate = lambda out: "ok" in _texts(out), timeout = 30)
    assert restores == [(inference_routes._RELOAD_ONLY_MODEL, [(identity, launch)])] and not by_name


@pytest.mark.asyncio
async def test_messages_are_read_while_a_model_loads(claw, monkeypatch):
    service, script, fake = claw

    async def slow_load(self, model):
        await asyncio.sleep(5)
        return True, ""

    monkeypatch.setattr(ModelKeeper, "load_model", slow_load)
    fake.inject_text("/model big/model-GGUF:Q4_K_M")
    await _sent(fake, 0)
    started = time.time()
    seq = len(fake.sent)
    fake.inject_text("hello?")
    out = await _sent(fake, seq, predicate = lambda o: "ok" in _texts(o))
    assert "ok" in _texts(out) and time.time() - started < 4


@pytest.mark.asyncio
async def test_an_album_is_one_turn(claw, tmp_path):
    """Telegram sends an album as one update per photo, with the caption on the first."""
    from PIL import Image

    service, script, fake = claw
    for n in range(3):
        Image.new("RGB", (8, 8), (n, 2, 3)).save(tmp_path / f"p{n}.png")
        fake.inject_photo(
            str(tmp_path / f"p{n}.png"), caption = "compare these" if n == 0 else "", media_group = "a1"
        )
    await _sent(fake, 0)
    await asyncio.sleep(1)
    assert len(script.calls) == 1
    asked = script.calls[0]["messages"][-1]["content"]
    assert "compare these" in asked and asked.count("[Image received") == 3


@pytest.mark.asyncio
async def test_new_without_a_ready_model_writes_the_note_later(claw, monkeypatch):
    """/new while the model is unloaded, then a note request that fails once: the old
    conversation still gets its HISTORY.md note, after the next answered turns."""
    service, script, fake = claw
    ready = {"now": True}
    real_state = ModelKeeper.model_state

    async def state(self):
        answer = await real_state(self)
        return {**answer, "ready": ready["now"]}

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    summaries = []

    def reply(messages, context, thread):
        if context is None:  # the summary request
            summaries.append(1)
            if len(summaries) == 1:
                return TurnFailed("busy", "the model is busy")
            return "Talked about the beagle Biscuit."
        return "ok"

    script.reply = reply
    fake.inject_text("My dog Biscuit is a beagle.")
    await _sent(fake, 0)
    ready["now"] = False
    seq = len(fake.sent)
    fake.inject_text("/new")
    await _sent(fake, seq)
    await asyncio.sleep(0.5)
    assert summaries == [] and store.get_state(conversation.PENDING_KEY)
    ready["now"] = True
    history = Path(workspace.workspace_dir()) / workspace.HISTORY_FILE
    for question in ("first", "second"):
        seq = len(fake.sent)
        fake.inject_text(question)
        await _sent(fake, seq)
        deadline = time.time() + 5
        while time.time() < deadline and len(summaries) < (1 if question == "first" else 2):
            await asyncio.sleep(0.05)
    deadline = time.time() + 5
    while time.time() < deadline and store.get_state(conversation.PENDING_KEY):
        await asyncio.sleep(0.05)
    assert len(summaries) == 2 and not store.get_state(conversation.PENDING_KEY)
    assert "Biscuit" in history.read_text() and "[RAW]" not in history.read_text()


@pytest.mark.asyncio
async def test_a_job_failure_during_an_outage_is_reported_afterwards(claw, monkeypatch):
    from core.claw import jobs

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    jobs.manage(
        {
            "action": "add",
            "name": "news",
            "schedule": "daily 09:00",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )
    script.reply = lambda messages, context, thread: TurnFailed("connection", "network is down")
    fake.fail_next["sendMessage"] = 20
    jobs.manage({"action": "run", "name": "news"}, "UTC")
    service.runner.wake.set()
    await _job_finished(service, "news", 1, timeout = 60)
    await _wait_queued(service)
    fake.fail_next["sendMessage"] = 0
    service.delivery.wake()
    await _wait_sent_all()
    assert any(t.startswith("[claw] Job news failed (connection)") for t in _texts(fake.sent))


@pytest.mark.asyncio
async def test_a_message_read_while_the_database_is_busy_is_read_again(claw, monkeypatch):
    """A large chat deletion in Studio can hold the database past its busy timeout: the update
    is not acknowledged, so Telegram sends it again."""
    import sqlite3

    service, script, fake = claw
    real = store.add_inbound
    failures = [sqlite3.OperationalError("database is locked")]

    def busy(*args, **kwargs):
        if failures:
            raise failures.pop()
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "add_inbound", busy)
    fake.inject_text("are you there?")
    out = await _sent(fake, 0, timeout = 15)
    assert _texts(out) == ["ok"] and not failures
