# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ClawService end to end against the fake Bot API, with the model replaced by a script."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Callable, Optional

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import conversation, delivery, engine, lane, runner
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
            raise TurnFailed("cancelled")
        for part in self.steps:
            if on_text is not None and part.get("type") == "text":
                on_text(part["text"])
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


async def model_ready(keeper) -> dict:
    return {
        "ready": True,
        "loading": False,
        "model": "fake-model",
        "context": 32768,
        "vision": False,
    }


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
    monkeypatch.setattr(ModelKeeper, "model_state", model_ready)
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
async def test_an_answer_written_before_the_last_tool_call_is_sent(claw):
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
async def test_stop_cancels_the_turn(claw):
    service, script, fake = claw
    script.delay = 30
    fake.inject_text("write an essay")
    await asyncio.sleep(0.5)
    fake.inject_text("/stop")
    out = await _sent(fake, 0)
    assert _texts(out) == ["[claw] Stopped."]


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
    service.runner.sync_heartbeat()
    assert not store.get_job("heartbeat")["enabled"]
    seq = len(fake.sent)
    fake.inject_text("/heartbeat on")
    await _sent(fake, seq)
    job = store.get_job("heartbeat")
    assert job["enabled"] and job["consecutiveFailures"] == 0


@pytest.mark.asyncio
async def test_turning_the_heartbeat_on_again_waits_one_interval(claw):
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    workspace.heartbeat_add("Check the render")
    seq = len(fake.sent)
    fake.inject_text("/heartbeat off")
    await _sent(fake, seq)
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
    service, script, fake = claw
    attempts = []

    def reply(messages, context, thread):
        attempts.append(1)
        return TurnFailed("timeout", "No answer within 1800 s.") if len(attempts) == 1 else "alive"

    script.reply = reply
    fake.inject_text("research something huge")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Could not answer (timeout)")
    assert len(attempts) == 1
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
async def test_undelivered_reply_is_kept_and_resent_without_rerunning(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = lambda messages, context, thread: "the answer"
    fake.fail_next["sendMessage"] = 20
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
    assert len(script.calls) == 1
    await _wait_sent_all()


@pytest.mark.asyncio
async def test_a_scheduled_run_queued_before_a_pause_does_not_start(claw):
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
    service, script, fake = claw

    def reply(messages, context, thread):
        service.running = False
        return TurnFailed("cancelled")

    script.reply = reply
    fake.inject_text("question")
    assert await _wait_status(["running"]) == ["running"]
    await asyncio.sleep(0.3)
    assert await _wait_status(["running"]) == ["running"]
    assert not [m for m in fake.sent if m["method"] != "sendChatAction"]
    service.running = True
    await service.stop()
    assert _inbound_statuses() == ["queued"]


@pytest.mark.asyncio
async def test_failed_second_chunk_does_not_repeat_the_first(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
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
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = lambda messages, context, thread: "for the first owner"
    fake.fail_next["sendMessage"] = 20
    fake.inject_text("question")
    await _wait_queued(service)
    fake.fail_next["sendMessage"] = 0
    service.config["telegram"]["owner_chat_id"] = OWNER_ID + 1
    service.delivery.wake()
    await _wait_sent_all()
    assert "for the first owner" not in _texts(fake.sent)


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
    script.delay = 30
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
async def test_blocked_bot_gets_each_answer_once_after_unblocking(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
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
    await _wait_sent_all()
    calls = len(script.calls)
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert _texts(out) == ["Nothing to retry."]
    assert len(script.calls) == calls
    assert await _wait_status(["failed", "done"]) == ["failed", "done"]


@pytest.mark.asyncio
async def test_a_second_claw_on_the_same_home_is_refused(claw):
    service, script, fake = claw
    job = store.create_job("r", "R", {"kind": "interval", "minutes": 60}, "UTC", "always", None)
    run = store.request_run(job["id"])
    store.start_run(run["id"], "thread")
    other = claw_service.ClawService(None)
    with pytest.raises(claw_service.ClawConflict):
        await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert store.recent_runs(job["id"], 1)[0]["status"] == "running"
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
    service, script, fake = claw
    script.delay = 1.0
    found = []

    def reply(messages, context, thread):
        text = _last_user_text(messages)
        if text.endswith("question C"):
            found.append(tools.execute("search_past_conversations", {"query": "follow-up"}))
        return f"answer to {text[-1:]}"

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
    assert len(found) == 1 and "owner: follow-up B" in found[0] and "you: answer to B" in found[0]


async def _wait_turn(service, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and not service.lane.turn_active:
        await asyncio.sleep(0.05)
    assert service.lane.turn_active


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
    assert store.request_run(store.get_job("q")["id"])


@pytest.mark.asyncio
async def test_an_unloaded_model_comes_back_as_it_was_launched(claw, monkeypatch):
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
    loaded["now"] = False
    await turn("second")
    assert restores == [(inference_routes._RELOAD_ONLY_MODEL, [(identity, launch)])] and not by_name
    loaded["now"], stash[:] = False, []
    service.config["model"] = "org/other-GGUF:Q8_0"
    await turn("third")
    assert by_name == ["org/other-GGUF:Q8_0"] and len(restores) == 1


@pytest.mark.asyncio
async def test_a_message_read_while_the_database_is_busy_is_read_again(claw, monkeypatch):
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


@pytest.mark.asyncio
async def test_a_message_withdrawn_after_the_lane_read_it_is_not_answered(claw):
    service, script, fake = claw
    row = store.add_inbound("studio", "studio:late", "never mind", [], sent_at = store.now_ms())
    queued = store.queued_inbound(service.telegram_binding())
    assert [item["id"] for item in queued] == [row["id"]]
    assert store.remove_queued(row["id"]) == "removed"
    await service.lane.chat_turn(queued)
    assert script.calls == []
    assert store.inbound_by_key("studio:late")["status"] == "removed"


@pytest.mark.asyncio
async def test_a_new_time_zone_reaches_the_existing_heartbeat(claw):
    service, script, fake = claw
    fake.inject_text("/heartbeat on")
    await _sent(fake, 0)
    assert store.get_job("heartbeat")["timezone"] == "Europe/Berlin"
    config = claw_config.load_config()
    config["timezone"] = "America/New_York"
    claw_config.save_config(config)
    await service.apply_settings({"timezone": "America/New_York"})
    assert store.get_job("heartbeat")["timezone"] == "America/New_York"


@pytest.mark.asyncio
async def test_a_new_time_zone_moves_the_jobs_too(claw):
    from core.claw import jobs

    service, script, fake = claw
    jobs.manage(
        {"action": "add", "name": "news", "schedule": "daily 09:00", "goal": "x"}, "Europe/Berlin"
    )
    await service.apply_settings({"timezone": "America/New_York"})
    job = store.get_job("news")
    assert job["timezone"] == "America/New_York"
    assert store.local_time(job["nextRunAt"], "America/New_York").strftime("%H:%M") == "09:00"


def _once(name: str = "stretch") -> dict:
    from core.claw import jobs
    jobs.manage(
        {"action": "add", "name": name, "schedule": "in 20m", "goal": "g", "deliver": "always"},
        "UTC",
    )
    return store.get_job(name)


@pytest.mark.asyncio
async def test_a_reminder_that_found_no_model_is_tried_again(claw, monkeypatch):
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", (0.2, 0.2))
    service, script, fake = claw
    job = _once()

    def reply(messages, context, thread):
        if len(script.calls) < 3:
            return TurnFailed("no_model", "No model.")
        tools.execute("job_done", {"notify": True, "message": "Time to stretch."})
        return "done"

    script.reply = reply
    _run_job(service, "stretch")
    out = await _sent(fake, 0)
    assert len(out) == 1 and "Time to stretch." in out[0]["text"]
    (run,) = store.recent_runs(job["id"])
    assert run["status"] == "succeeded" and run["attempt"] == 2 and run["error"] is None
    assert store.get_job("stretch")["consecutiveFailures"] == 0


@pytest.mark.asyncio
async def test_a_run_that_used_a_tool_is_not_repeated(claw, monkeypatch):
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", (0.1,))
    service, script, fake = claw
    job = _once()
    failure = TurnFailed("connection", "Lost.")
    failure.partial = [{"type": "tool-call", "toolName": "terminal", "args": {}}]
    script.reply = lambda messages, context, thread: failure
    _run_job(service, "stretch")
    await _job_finished(service, "stretch", 1)
    await asyncio.sleep(0.4)
    assert len(script.calls) == 1 and store.recent_runs(job["id"])[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_retries_run_out_with_one_alert(claw, monkeypatch):
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", (0.1, 0.1))
    service, script, fake = claw
    _once()
    script.reply = lambda messages, context, thread: TurnFailed("busy", "Busy.")
    _run_job(service, "stretch")
    out = await _sent(fake, 0)
    await asyncio.sleep(0.3)
    assert len(script.calls) == 3
    assert [m for m in fake.sent if m["method"] == "sendMessage"] == out
    assert "Busy (tried 3 times)." in out[0]["text"]


@pytest.mark.asyncio
async def test_run_now_starts_a_waiting_retry(claw):
    from core.claw import jobs

    service, script, fake = claw
    job = _once()
    script.reply = lambda messages, context, thread: TurnFailed("no_model", "No model.")
    _run_job(service, "stretch")
    assert await _until(lambda: any(r["retryAt"] for r in store.recent_runs(job["id"], 1)))
    assert "retrying" in jobs.list_text() and store.queued_runs() == []
    assert "will run now" in jobs.manage({"action": "run", "name": "stretch"}, "UTC")
    assert [r["source"] for r in store.queued_runs()] == ["manual"]


@pytest.mark.asyncio
async def test_a_recurring_job_leaves_the_retry_to_its_schedule(claw):
    from core.claw import jobs

    service, script, fake = claw
    jobs.manage({"action": "add", "name": "often", "schedule": "every 5m", "goal": "g"}, "UTC")
    job = store.get_job("often")
    now = store.now_ms()
    store.update_job(job["id"], nextRunAt = now - 1, anchorAt = now - 5 * 60_000 + 30_000)
    script.reply = lambda messages, context, thread: TurnFailed("no_model", "No model.")
    service.runner.wake.set()
    await _job_finished(service, "often", 1)
    assert store.recent_runs(job["id"], 1)[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_a_run_that_keeps_killing_studio_is_given_up(claw):
    service, script, fake = claw
    await service.stop()
    job = _once()
    store.request_run(job["id"])
    (run,) = store.queued_runs()
    for _ in range(store.MAX_RESTARTS):
        store.start_run(run["id"], str(uuid.uuid4()))
        assert store.requeue_running_runs() == 1
    store.start_run(run["id"], str(uuid.uuid4()))
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0)
    assert "Job stretch failed (interrupted)" in out[0]["text"]
    assert script.calls == [] and store.recent_runs(job["id"], 1)[0]["errorCode"] == "interrupted"


@pytest.mark.asyncio
async def test_a_message_that_keeps_killing_studio_waits_for_retry(claw):
    service, script, fake = claw
    await service.stop()
    row = await _window(service, "boom")
    for _ in range(store.MAX_RESTARTS + 1):
        store.claim_inbound([row["id"]])
        if _ < store.MAX_RESTARTS:
            assert store.give_up_running() == 0 and store.requeue_running() == 1
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0)
    assert "Send /retry" in out[0]["text"] and script.calls == []
    assert "Retrying 1" in await service.retry()
    assert await _until(lambda: _inbound_statuses() == ["done"])


@pytest.mark.asyncio
async def test_quiet_hours_hold_scheduled_heartbeats(claw):
    service, script, fake = claw
    workspace.heartbeat_add("Check the render")
    local = store.local_time(store.now_ms(), "Europe/Berlin")
    start = f"{(local.hour - 1) % 24:02d}:00"
    end = f"{(local.hour + 2) % 24:02d}:00"
    config = claw_config.load_config()
    config["heartbeat"] = {
        "enabled": True, "every_minutes": 30, "quiet_start": start, "quiet_end": end
    }  # fmt: skip
    claw_config.save_config(config)
    await service.apply_settings({"heartbeat": {}})
    job = store.get_job("heartbeat")
    assert store.local_time(job["nextRunAt"], "Europe/Berlin").strftime("%H:%M") == end
    _run_job(service, "heartbeat")
    await asyncio.sleep(0.5)
    assert script.calls == [] and store.recent_runs(job["id"], 1) == []
    config["heartbeat"]["quiet_end"] = None
    claw_config.save_config(config)
    await service.apply_settings({"heartbeat": {}})
    assert store.get_job("heartbeat")["nextRunAt"] - store.now_ms() <= 30 * 60_000


@pytest.mark.asyncio
async def test_a_late_run_says_so(claw):
    service, script, fake = claw
    job = _once()
    store.update_job(job["id"], nextRunAt = store.now_ms() - 3 * 3600_000)
    service.runner.wake.set()
    assert await _until(lambda: bool(script.calls))
    assert "starts late" in script.calls[0]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_sent_files_are_pruned_without_telegram(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(engine, "run_turn", Script())
    monkeypatch.setattr(ModelKeeper, "model_state", model_ready)
    pruned = asyncio.Event()
    monkeypatch.setattr(delivery, "prune_sent_files", pruned.set)
    service = claw_service.ClawService(None)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    try:
        assert service.telegram is None
        await asyncio.wait_for(pruned.wait(), 5)
    finally:
        await service.stop()
