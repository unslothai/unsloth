# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sqlite3
import time
import uuid
from typing import Any, Callable

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import conversation, delivery, engine, jobs, lane, runner
from core.claw import service as claw_service
from core.claw import store, tools, workspace
from core.claw.channels.base import Inbound
from core.claw.channels.telegram import TelegramError
from core.claw.engine import TurnFailed, TurnResult
from core.claw.lane import ChatLane
from core.claw.models import ModelKeeper
from core.claw.runner import JobRunner
from core.scheduled_tasks.scheduler import _shown_branch
from storage import studio_db

from ._fake_telegram_api import OWNER_ID, STRANGER_ID, FakeTelegram

pytestmark = pytest.mark.asyncio

TOKEN = "123456789:TEST_token_for_the_claw_service_tests_x"


class Script:
    """Stands in for engine.run_turn."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply: Callable[..., Any] = lambda messages, context, thread: "ok"
        self.delay = 0.0
        self.steps: list = []

    async def __call__(
        self,
        app,
        *,
        messages,
        tool_fields,
        model,
        cancel_event,
        extra_fields = None,
        claw_context = None,
        on_text = None,
        **_kwargs,
    ):
        extra = extra_fields or {}
        thread_id = extra.get("thread_id")
        self.calls.append(
            {
                "messages": messages,
                "thread_id": thread_id,
                "tools": tool_fields,
                "kind": claw_context.kind if claw_context else None,
                "extra": extra,
                "cancel": cancel_event,
                "model": model,
            }
        )
        for part in self.steps:
            if on_text is not None and part.get("type") == "text":
                on_text(part["text"])
        until = time.monotonic() + self.delay
        while not cancel_event.is_set() and time.monotonic() < until:
            await asyncio.sleep(0.05)
        if cancel_event.is_set():
            raise TurnFailed("cancelled")
        token = tools.activate(claw_context)
        try:
            text = self.reply(messages, claw_context, thread_id)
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
            replay = {},
            usage = {"prompt_tokens": 100},
            started_at = now,
            finished_at = now + 1,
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


def _messages(fake: FakeTelegram, seq: int = 0) -> list[dict]:
    return [m for m in fake.sent_after(seq) if m["method"] != "sendChatAction"]


async def _until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


async def _sent(
    fake: FakeTelegram,
    seq: int,
    count: int = 1,
    timeout: float = 10.0,
    predicate = None,
) -> list[dict]:
    def arrived():
        out = _messages(fake, seq)
        return len(out) >= count and (predicate is None or predicate(out))

    await _until(arrived, timeout)
    return _messages(fake, seq)


def _texts(out: list[dict]) -> list[str]:
    return [m.get("text") or m.get("caption") or "" for m in out]


async def _say(fake: FakeTelegram, text: str, **wait) -> list[str]:
    """The owner writes `text`; returns what the bot sent since."""
    seq = len(fake.sent)
    fake.inject_text(text)
    return _texts(await _sent(fake, seq, **wait))


def _inbound_statuses() -> list[str]:
    with store.connect() as conn:
        query = "SELECT status FROM claw_inbound ORDER BY created_at"
        return [r["status"] for r in conn.execute(query)]


async def _settled(*statuses: str) -> None:
    await _until(lambda: _inbound_statuses() == list(statuses), 20)
    assert _inbound_statuses() == list(statuses)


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


def _run_job(
    service,
    slug: str,
    late_ms: int = 1,
) -> None:
    store.update_job(store.get_job(slug)["id"], nextRunAt = store.now_ms() - late_ms)
    service.runner.wake.set()


async def _job_finished(
    service,
    slug: str,
    count: int,
    timeout: float = 15,
) -> list[dict]:
    def finished():
        return [
            e
            for e in service.events.recent()
            if e["type"] == "job_run" and e.get("job") == slug and e.get("phase") == "finished"
        ]

    await _until(lambda: len(finished()) >= count, timeout)
    return finished()


def _add_job(
    name: str,
    schedule: str = "in 20m",
    **fields,
) -> dict:
    fields = {"goal": "x", "deliver": "always", **fields}
    jobs.manage({"action": "add", "name": name, "schedule": schedule, **fields}, "UTC")
    return store.get_job(name)


def _answers(*replies):
    """A script reply that gives each of `replies` in turn, then repeats the last."""
    left = list(replies)
    return lambda messages, context, thread: left.pop(0) if len(left) > 1 else left[0]


def _reports(
    message: str,
    state: str = "",
    notify: bool = True,
):
    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": notify, "message": message, "state": state})
        return "done"

    return reply


def _fail_once(
    monkeypatch,
    owner,
    name: str,
    error: Exception,
    call: int = 1,
) -> list:
    """Make the `call`th call of owner.name raise; returns the calls made."""
    real, calls = getattr(owner, name), []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == call:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, flaky)
    return calls


async def _start(service) -> None:
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")


def _last_text(messages) -> str:
    return str(next(m for m in reversed(messages) if m["role"] == "user")["content"])


def _thread() -> str:
    return store.get_state(conversation.THREAD_STATE_KEY)


async def _outbox_empty() -> None:
    assert await _until(lambda: store.outbox_count() == 0, 20)


async def test_an_answer_before_and_after_a_tool_call_is_delivered_and_saved(claw):
    _service, script, fake = claw
    edit = {"toolCallId": "c1", "toolName": "edit_file", "args": {}, "result": "ok"}
    script.steps = [
        {"type": "reasoning", "text": "Read it first."},
        {"type": "text", "text": "All three runners passed."},
        {"type": "tool-call", **edit},
    ]
    script.reply = _answers("**Hello** <you> & welcome")
    out = await _say(fake, "hi", count = 2)
    assert out == ["All three runners passed.", "<b>Hello</b> &lt;you&gt; &amp; welcome"]
    assert _messages(fake)[0]["parse_mode"] == "HTML"
    call = script.calls[0]
    system, user = call["messages"][0], call["messages"][-1]
    assert call["kind"] == "chat"
    assert system["role"] == "system" and "# SOUL.md" in system["content"]
    assert user["role"] == "user" and user["content"].endswith("\nhi")
    assert user["content"].startswith("[") and "Europe/Berlin" in user["content"]
    assert call["tools"]["permission_mode"] == "off" and "python" in call["tools"]["enabled_tools"]
    saved = studio_db.list_chat_messages(_thread())
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert call["extra"]["thread_id"] == _thread()
    assert call["extra"]["user_message_id"] == saved[0]["id"]


async def test_stranger_and_group_messages_are_ignored(claw):
    service, script, fake = claw
    fake.inject_text("hello", from_id = STRANGER_ID)
    fake.inject_text("hello group", from_id = OWNER_ID, chat_id = -100)
    assert await _until(lambda: sum(e["type"] == "ignored" for e in service.events.recent()) == 2)
    assert await _say(fake, "hi") == ["ok"]
    assert len(_messages(fake)) == len(script.calls) == 1


@pytest.mark.parametrize("code", ["connection", "failed"])
async def test_a_failed_turn_is_retried(claw, monkeypatch, code):
    _service, script, fake = claw
    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (0.1, 0.1))
    script.reply = _answers(TurnFailed(code, "reset"), "recovered")
    assert await _say(fake, "hello") == ["recovered"]
    assert len(script.calls) == 2


@pytest.mark.parametrize(
    "failure, notice",
    [
        (TurnFailed("timeout", "No answer within 1800 s."), "[claw] Could not answer (timeout)"),
        (asyncio.CancelledError(), "[claw] The reply was interrupted"),
    ],
)
async def test_a_cut_turn_is_not_retried_and_keeps_the_lane(claw, failure, notice):
    _service, script, fake = claw
    script.reply = _answers(failure, "alive")
    (text,) = await _say(fake, "research something huge")
    assert text.startswith(notice) and len(script.calls) == 1
    assert await _say(fake, "are you there?") == ["alive"]
    assert script.calls[0]["cancel"] is not script.calls[1]["cancel"]


async def test_slash_commands(claw):
    _service, script, fake = claw
    assert await _say(fake, "/jobs") == ["No jobs yet."]
    assert "No job named 'ghost'" in (await _say(fake, "/run ghost"))[0]
    assert (await _say(fake, "/bogus"))[0].startswith("Unknown command /bogus")
    assert script.calls == []
    script.delay = 30
    fake.inject_text("write an essay")
    assert await _until(lambda: script.calls)
    assert await _say(fake, "/stop") == ["[claw] Stopped."]


async def test_job_on_finding_policy_and_repeats(claw):
    service, script, fake = claw
    _add_job("price-watch", "every 1h", goal = "search", deliver = "on_finding")

    async def run(count: int) -> dict:
        _run_job(service, "price-watch")
        return (await _job_finished(service, "price-watch", count))[-1]

    silent = await run(1)
    assert silent["outcome"] == "unreported" and not silent["delivered"]
    call, nudge = script.calls
    assert call["kind"] == "job" and "GOAL:\nsearch" in call["messages"][-1]["content"]
    assert "job" not in call["tools"]["enabled_tools"]
    assert "You did not call job_done" in nudge["messages"][-1]["content"]

    script.reply = _reports("", "up to 2e6", notify = False)
    await run(2)
    assert _messages(fake) == [] and workspace.read_job_state("price-watch") == "up to 2e6"
    script.reply = _reports("The price crossed 100!", "found")
    await run(3)
    (text,) = _texts(await _sent(fake, 0))
    assert "<b>price-watch</b>" in text and "The price crossed 100!" in text
    repeat = await run(4)
    assert repeat["outcome"] == "finding-repeat" and not repeat["delivered"]
    assert len(_messages(fake)) == 1


async def test_a_failing_job_alerts_once_then_runs_by_hand_while_paused(claw):
    service, script, fake = claw
    job = _add_job("digest", "daily 09:00")
    script.reply = _answers(TurnFailed("timeout", "No answer within 900 s."))
    for count in (1, 2):
        _run_job(service, "digest")
        await _job_finished(service, "digest", count)
    (notice,) = _texts(await _sent(fake, 0))
    assert notice.startswith("[claw] Job digest failed (timeout)")

    jobs.manage({"action": "pause", "name": "digest"}, "UTC")
    with store.connect() as conn:
        conn.execute(
            "INSERT INTO claw_job_runs (id, job_id, source, status, created_at)"
            " VALUES (?, ?, 'schedule', 'queued', ?)",
            (str(uuid.uuid4()), job["id"], store.now_ms()),
        )
    service.runner.wake.set()
    assert await _until(lambda: not store.queued_runs())
    assert len(store.recent_runs(job["id"], 5)) == len(script.calls) == 2

    script.reply = _reports("Here is the news.")
    out = await _say(fake, "/run digest", count = 3, timeout = 20)
    assert any("will run now" in t and "stays paused" in t for t in out)
    assert "[claw] Job digest is working again." in out
    assert "Here is the news." in out[-1]
    assert not store.get_job("digest")["enabled"]


async def test_heartbeat_needs_a_task_and_keeps_its_state(claw):
    service, script, fake = claw
    assert (await _say(fake, "/heartbeat on"))[0].startswith("Heartbeat is on")
    job = store.get_job("heartbeat")
    assert job["kind"] == "heartbeat" and job["enabled"]
    _run_job(service, "heartbeat")
    assert await _until(lambda: store.get_job("heartbeat")["nextRunAt"] > store.now_ms())
    assert script.calls == [] and store.recent_runs(job["id"], 1) == []

    workspace.heartbeat_add("Check the render")
    script.reply = _reports("", "Render at 40%.", notify = False)
    _run_job(service, "heartbeat")
    await _job_finished(service, "heartbeat", 1)

    def finish(messages, context, thread):
        tools.execute("heartbeat", {"action": "done", "task": "render"})
        return _reports("The render finished.")(messages, context, thread)

    script.reply = finish
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    assert _texts(await _sent(fake, seq)) == ["The render finished."]
    assert workspace.heartbeat_tasks() == []
    first, second = (call["messages"][-1]["content"] for call in script.calls)
    assert script.calls[0]["kind"] == "heartbeat" and "- Check the render" in first
    assert "PREVIOUS STATE:\nFirst check, no state yet." in first
    assert "PREVIOUS STATE:\nRender at 40%." in second


async def test_a_heartbeat_paused_by_failures_waits_one_interval_when_turned_on(claw):
    service, script, fake = claw
    await _say(fake, "/heartbeat on")
    workspace.heartbeat_add("Check the render")
    job = store.get_job("heartbeat")
    store.update_job(job["id"], consecutiveFailures = 4)
    script.reply = _answers(TurnFailed("timeout", "No answer."))
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    (notice,) = _texts(await _sent(fake, seq))
    assert "paused. /heartbeat on to try again" in notice
    assert not claw_config.load_config()["heartbeat"]["enabled"]
    service.runner.sync_heartbeat()
    assert not store.get_job("heartbeat")["enabled"]

    now = store.now_ms()
    store.update_job(job["id"], nextRunAt = now - 60_000, anchorAt = now - 30 * 60_000 + 11_000)
    await _say(fake, "/heartbeat on")
    job = store.get_job("heartbeat")
    assert job["enabled"] and job["consecutiveFailures"] == 0
    assert job["nextRunAt"] - now >= 30 * 60_000 and job["anchorAt"] == job["nextRunAt"]
    await asyncio.sleep(0.5)
    assert len(store.recent_runs(job["id"], 5)) == len(script.calls) == 1


async def test_quiet_hours_and_a_new_time_zone_move_the_schedule(claw):
    service, script, _fake = claw
    workspace.heartbeat_add("Check the render")
    _add_job("news", "daily 09:00")
    hour = store.local_time(store.now_ms(), "Europe/Berlin").hour
    start, end = f"{(hour - 1) % 24:02d}:00", f"{(hour + 2) % 24:02d}:00"
    config = claw_config.load_config()

    async def apply(zone = "Europe/Berlin", **heartbeat):
        config["timezone"] = zone
        config["heartbeat"].update(heartbeat)
        claw_config.save_config(config)
        await service.apply_settings({"timezone": zone, "heartbeat": {}})
        return store.get_job("heartbeat")

    job = await apply(enabled = True, every_minutes = 30, quiet_start = start, quiet_end = end)
    assert job["timezone"] == "Europe/Berlin"
    assert store.local_time(job["nextRunAt"], "Europe/Berlin").strftime("%H:%M") == end
    _run_job(service, "heartbeat")
    await asyncio.sleep(0.5)
    assert script.calls == [] and store.recent_runs(job["id"], 1) == []
    job = await apply("America/New_York", quiet_end = None)
    assert job["nextRunAt"] - store.now_ms() <= 30 * 60_000
    news = store.get_job("news")
    assert job["timezone"] == news["timezone"] == "America/New_York"
    assert store.local_time(news["nextRunAt"], "America/New_York").strftime("%H:%M") == "09:00"


async def test_a_new_owner_gets_a_new_thread(claw):
    _service, script, fake = claw
    await _say(fake, "hi")
    first = _thread()
    store.set_state(conversation.THREAD_OWNER_KEY, 424242)
    await _say(fake, "hi again")
    assert _thread() != first
    (message,) = script.calls[-1]["messages"][1:]
    assert message["content"].endswith("hi again")


@pytest.mark.parametrize("re_paired", [False, True])
async def test_an_undelivered_reply_is_resent_only_to_its_owner(claw, monkeypatch, re_paired):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = _answers("the answer")
    fake.fail_next["sendMessage"] = 20
    fake.inject_text("question")
    assert await _until(lambda: store.pending_outbox() and service.last_error, 30)
    assert [row["steps"] for row in store.pending_outbox()] == [[{"html": "the answer"}]]
    await _settled("done")
    fake.fail_next["sendMessage"] = 0
    if re_paired:
        service.config["telegram"]["owner_chat_id"] = OWNER_ID + 1
        service.delivery.wake()
    else:
        out = await _say(fake, "/retry", count = 2)
        assert "Resending 1 undelivered message(s)." in out
    await _outbox_empty()
    assert _texts(fake.sent).count("the answer") == (0 if re_paired else 1)
    assert len(script.calls) == 1


async def test_failed_second_chunk_does_not_repeat_the_first(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = _answers("\n\n".join(f"Paragraph {i}: " + "word " * 300 for i in range(6)))
    error = TelegramError("sendMessage", 502, "Bad Gateway")
    _fail_once(monkeypatch, service.telegram.client, "send_html_chunk", error, call = 2)
    fake.inject_text("a long answer please")
    assert await _until(lambda: store.pending_outbox() and service.last_error, 30)
    entry = store.pending_outbox()[0]
    assert entry["sent"] == 1 and len(entry["steps"]) >= 2
    service.delivery.wake()
    await _outbox_empty()
    text = "".join(_texts(fake.sent))
    assert [text.count(f"Paragraph {i}:") for i in range(6)] == [1] * 6
    assert len(script.calls) == 1


async def test_blocked_bot_gets_each_answer_once_after_unblocking(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = _answers("answer to A", "answer to B")

    async def blocked(chat_id, chunk):
        raise TelegramError("sendMessage", 403, "Forbidden: bot was blocked by the user")

    with monkeypatch.context() as patch:
        patch.setattr(service.telegram.client, "send_html_chunk", blocked)
        fake.inject_text("question A")
        await _settled("done")
        fake.inject_text("question B")
        await _settled("done", "done")
        assert store.outbox_count() == 2
    service.delivery.wake()
    await _outbox_empty()
    texts = [t for t in _texts(fake.sent) if t.startswith("answer to")]
    assert texts == ["answer to A", "answer to B"]
    assert len(script.calls) == 2


async def test_retry_does_not_answer_an_older_failure_out_of_order(claw):
    _service, script, fake = claw
    failure = TurnFailed("failed", "template error")
    script.reply = lambda m, c, t: failure if _last_text(m).endswith("A") else "answer to B"
    fake.inject_text("question A")
    await _settled("failed")
    await _say(fake, "question B", timeout = 20, predicate = lambda o: "answer to B" in _texts(o))
    await _outbox_empty()
    calls = len(script.calls)
    assert await _say(fake, "/retry") == ["Nothing to retry."]
    assert len(script.calls) == calls
    await _settled("failed", "done")


async def test_a_turn_cut_by_shutdown_stays_queued(claw):
    service, script, fake = claw

    def cut(messages, context, thread):
        service.running = False
        return TurnFailed("cancelled")

    script.reply = cut
    fake.inject_text("question")
    assert await _until(lambda: not service.running)
    await asyncio.sleep(0.3)
    assert _inbound_statuses() == ["running"] and _messages(fake) == []
    service.running = True
    await service.stop()
    assert _inbound_statuses() == ["queued"]


async def test_one_off_job_interrupted_by_a_restart_still_runs(claw):
    service, script, fake = claw
    job = _add_job("stretch")
    script.reply = _reports("Time to stretch.")
    script.delay = 30
    store.update_job(job["id"], schedule = {"kind": "once", "at": 0})
    _run_job(service, "stretch")
    assert await _until(lambda: script.calls, 20)
    assert store.get_job("stretch")["nextRunAt"] is None
    await service.stop()
    script.delay = 0
    await _start(service)
    out = await _sent(fake, 0, timeout = 30, predicate = lambda o: "Time to" in "".join(_texts(o)))
    assert any("Time to stretch." in t for t in _texts(out))
    assert store.recent_runs(job["id"], 1)[0]["delivered"] is True


async def test_one_claw_holds_the_home_until_it_stops_or_fails_to_start(claw, monkeypatch):
    service, _script, _fake = claw
    job = _add_job("r")
    store.start_run(store.request_run(job["id"])["id"], "thread")
    other = claw_service.ClawService(None)
    with pytest.raises(claw_service.ClawConflict):
        await _start(other)
    assert store.recent_runs(job["id"], 1)[0]["status"] == "running"
    assert service.running and not other.running

    service.spawn(asyncio.Event().wait(), "claw-test")
    await asyncio.sleep(0)
    (task,) = [t for t in service._background if t.get_name() == "claw-test"]
    await service.stop()
    assert task.cancelled()

    _fail_once(monkeypatch, service, "_prepare", OSError("out is not a directory"))
    with pytest.raises(OSError):
        await _start(service)
    assert not service.running and service.telegram is None and service._home_lock is None
    await _start(service)
    assert service.running


async def test_messages_during_a_turn_are_merged_and_stay_before_new(claw):
    service, script, fake = claw
    script.delay = 1.0
    found = []

    def reply(messages, context, thread):
        text = _last_text(messages)
        if text.endswith("question D"):
            found.append(tools.execute("search_past_conversations", {"query": "follow-up"}))
        return f"answer to {text[-1:]}"

    script.reply = reply
    old_thread = _thread()
    fake.inject_text("question A")
    assert await _until(lambda: service.lane.turn_active)
    for text in ("follow-up B", "follow-up C", "/new", "question D"):
        fake.inject_text(text)
    await _sent(fake, 0, timeout = 30, predicate = lambda o: "answer to D" in _texts(o))
    first, second, last = (c["messages"] for c in script.calls if c["kind"] == "chat")
    assert second[-2] == {"role": "assistant", "content": "answer to A"}
    assert "follow-up B" in second[-1]["content"] and "follow-up C" in second[-1]["content"]
    assert "follow-up" not in str(last)
    assert _thread() != old_thread
    old, new = (_shown_branch(studio_db.list_chat_messages(t)) for t in (old_thread, _thread()))
    assert [m["role"] for m in old] == ["user", "assistant", "user", "user", "assistant"]
    assert "follow-up B" in str(old) and "'answer to C'" in str(old)
    assert "follow-up" not in str(new)
    assert "question D" in str(new) and "'answer to D'" in str(new)
    (hit,) = found
    assert "owner: follow-up B" in hit and "you: answer to C" in hit


@pytest.mark.parametrize(
    "call, error, event",
    [
        ("queued_inbound", RuntimeError("boom"), "chat loop failed"),
        ("add_inbound", sqlite3.OperationalError("database is locked"), ""),
    ],
)
async def test_a_message_survives_a_store_failure(claw, monkeypatch, call, error, event):
    service, _script, fake = claw
    calls = _fail_once(monkeypatch, store, call, error)
    service.lane.wake.set()
    assert await _say(fake, "are you there?", timeout = 15) == ["ok"]
    assert len(calls) > 1
    assert any(event in e.get("text", "") for e in service.events.recent())


async def test_a_crash_in_a_turn_or_a_job_is_reported_and_retried(claw, monkeypatch):
    service, script, fake = claw
    script.reply = _answers("the answer")
    _fail_once(monkeypatch, ChatLane, "answer", RuntimeError("disk full"))
    (text,) = await _say(fake, "make a plot")
    assert text.startswith("[claw] Internal error: disk full")
    await _settled("failed")
    await _say(fake, "/retry", timeout = 20, predicate = lambda o: "the answer" in _texts(o))
    roles = [m["role"] for m in studio_db.list_chat_messages(_thread())]
    assert roles.count("user") == 1

    job = _add_job("q", "daily 09:00")
    _fail_once(monkeypatch, JobRunner, "wait_model", RuntimeError("disk full"))
    _run_job(service, "q")
    (finished,) = await _job_finished(service, "q", 1)
    assert finished["status"] == "failed" and finished["outcome"] is None
    assert store.request_run(job["id"])


async def test_an_unloaded_model_comes_back_as_it_was_launched(claw, monkeypatch):
    import core.inference.llama_keepwarm as keepwarm
    import routes.inference as inference_routes

    service, _script, fake = claw
    service.config["model"] = "org/model-GGUF:Q4_K_M"
    loaded = True
    identity = ("org/model-GGUF", "Q4_K_M", "org/model-GGUF")
    launch = {"kwargs": {"context_length": 65536, "llama_extra_args": ["-ctk", "q8_0"]}}
    stash, restores, by_name = [], [], []

    async def state(self):
        return {**await model_ready(self), "ready": loaded, "model": None}

    async def reload_only(requested, request, subject):
        nonlocal loaded
        restores.append((requested, list(stash)))
        loaded = True

    async def load_by_name(request, fastapi_request, subject, **kwargs):
        nonlocal loaded
        by_name.append((request.model_path, request.gguf_variant))
        loaded = True

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    monkeypatch.setattr(inference_routes, "load_model_gated", load_by_name)
    monkeypatch.setattr(inference_routes, "_maybe_auto_switch_model", reload_only)
    for name, fake_call in {
        "loaded_identity": lambda: identity if loaded else None,
        "launch_to_replay": lambda backend = None: launch if loaded else None,
        "get_last_unloaded_model": lambda: stash[-1][0] if stash else None,
        "stash_for_reload": lambda ident, intent = None: stash.append((ident, intent)),
    }.items():
        monkeypatch.setattr(keepwarm, name, fake_call)

    async def turn(text):
        assert "ok" in await _say(fake, text, timeout = 30, predicate = lambda o: "ok" in _texts(o))

    await turn("first")
    loaded = False
    await turn("second")
    assert restores == [(inference_routes._RELOAD_ONLY_MODEL, [(identity, launch)])] and not by_name
    loaded, stash[:] = False, []
    service.config["model"] = "org/other-GGUF:Q8_0"
    await turn("third")
    assert (await service.models.load_model("C:\\models\\qwen.gguf"))[0]
    assert by_name == [("org/other-GGUF", "Q8_0"), ("C:\\models\\qwen.gguf", None)]
    assert len(restores) == 1


async def test_a_message_withdrawn_after_the_lane_read_it_is_not_answered(claw):
    service, script, _fake = claw
    row = store.add_inbound("studio", "studio:late", "never mind", [], sent_at = store.now_ms())
    queued = store.queued_inbound(service.telegram_binding())
    assert [item["id"] for item in queued] == [row["id"]]
    assert store.remove_queued(row["id"]) == "removed"
    await service.lane.chat_turn(queued)
    assert script.calls == []
    assert store.inbound_by_key("studio:late")["status"] == "removed"


async def test_a_late_reminder_that_found_no_model_is_tried_again(claw, monkeypatch):
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", (0.2, 0.2))
    service, script, fake = claw
    job = _add_job("stretch")

    def reply(*args):
        if len(script.calls) < 3:
            return TurnFailed("no_model", "No model.")
        return _reports("Time to stretch.")(*args)

    script.reply = reply
    _run_job(service, "stretch", late_ms = 3 * 3600_000)
    (text,) = _texts(await _sent(fake, 0))
    assert "Time to stretch." in text
    assert "starts late" in script.calls[0]["messages"][-1]["content"]
    (run,) = store.recent_runs(job["id"])
    assert run["status"] == "succeeded" and run["attempt"] == 2 and run["error"] is None
    assert store.get_job("stretch")["consecutiveFailures"] == 0


@pytest.mark.parametrize(
    "code, schedule, retry_s, used_tool, calls",
    [
        ("busy", "in 20m", 0.1, False, 3),
        ("connection", "in 20m", 0.1, True, 1),
        ("no_model", "every 5m", 60, False, 1),
    ],
    ids = ["retries_run_out", "used_a_tool", "next_run_is_sooner"],
)
async def test_a_run_is_given_up_with_one_alert(
    claw, monkeypatch, code, schedule, retry_s, used_tool, calls
):
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", (retry_s, retry_s))
    service, script, fake = claw
    job = _add_job("stretch", schedule)
    store.update_job(job["id"], anchorAt = store.now_ms() - 5 * 60_000 + 30_000)
    failure = TurnFailed(code, "Lost.")
    if used_tool:
        failure.partial = [{"type": "tool-call", "toolName": "terminal", "args": {}}]
    script.reply = _answers(failure)
    _run_job(service, "stretch")
    await _sent(fake, 0)
    await asyncio.sleep(0.4)
    (alert,) = _texts(_messages(fake))
    assert len(script.calls) == calls and ("(tried 3 times)" in alert) == (calls == 3)
    assert store.recent_runs(job["id"])[0]["status"] == "failed"


async def test_run_now_starts_a_waiting_retry(claw):
    service, script, _fake = claw
    job = _add_job("stretch")
    script.reply = _answers(TurnFailed("no_model", "No model."))
    _run_job(service, "stretch")
    assert await _until(lambda: any(r["retryAt"] for r in store.recent_runs(job["id"], 1)))
    assert "retrying" in jobs.list_text() and store.queued_runs() == []
    assert "will run now" in jobs.manage({"action": "run", "name": "stretch"}, "UTC")
    assert [r["source"] for r in store.queued_runs()] == ["manual"]


async def test_what_keeps_killing_studio_is_given_up(claw):
    service, script, fake = claw
    await service.stop()
    job = _add_job("stretch")
    run = store.request_run(job["id"])
    row = await _window(service, "boom")
    for restart in range(store.MAX_RESTARTS + 1):
        if restart:
            assert store.give_up_running() == 0
            assert store.requeue_running() == store.requeue_running_runs() == 1
        store.start_run(run["id"], str(uuid.uuid4()))
        store.claim_inbound([row["id"]])
    await _start(service)
    out = "".join(_texts(await _sent(fake, 0, count = 2)))
    assert "Job stretch failed (interrupted)" in out and "Send /retry" in out
    assert script.calls == [] and store.recent_runs(job["id"], 1)[0]["errorCode"] == "interrupted"
    assert "Retrying 1" in await service.retry()
    await _settled("done")
