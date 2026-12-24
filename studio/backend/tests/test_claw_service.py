# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import time
import uuid
from types import SimpleNamespace
from typing import Any, Callable

import httpx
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
from core.inference import external_provider
from core.scheduled_tasks.scheduler import _shown_branch
from storage import studio_db

from ._fake_telegram_api import OWNER_ID, STRANGER_ID, FakeTelegram

pytestmark = pytest.mark.asyncio

TOKEN = "123456789:TEST_token_for_the_claw_service_tests_x"


class Script:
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


@pytest.fixture(autouse = True)
def fresh_provider_clients(monkeypatch):
    # The shared clients keep connections from an earlier test's closed event loop.
    for name in ("_http_client", "_loopback_http_client"):
        monkeypatch.setattr(external_provider, name, httpx.AsyncClient(trust_env = False))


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


def _run_job(service, slug: str) -> None:
    store.update_job(store.get_job(slug)["id"], nextRunAt = store.now_ms() - 1)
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


@pytest.mark.parametrize("lines", [150, 5])
async def test_after_a_long_reply_the_next_message_says_how_it_ended(claw, monkeypatch, lines):
    async def small_model(keeper) -> dict:
        return {**await model_ready(keeper), "context": 4096}

    _service, script, fake = claw
    monkeypatch.setattr(ModelKeeper, "model_state", small_model)
    story = "\n".join(f"part {n} of the story" for n in range(1, lines + 1))
    script.reply = _answers(story, "ok")
    told, said = await _say(fake, "Tell me a story", count = 2)
    assert "only 4,096 tokens" in told and said == story
    assert await _say(fake, "continue") == ["ok"]
    newest = script.calls[1]["messages"][-1]["content"]
    assert newest.endswith("\ncontinue")
    assert (f"part {lines} of the story\n[End of your last reply]" in newest) == (lines == 150)
    assert "part 1 of the story" not in newest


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
    assert call["extra"]["context_overflow"] == "truncate_oldest"
    assert call["extra"].get("context_policy") != "rolling"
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


async def test_a_job_that_hits_its_time_limit_says_how_to_raise_it(claw, monkeypatch):
    service, script, fake = claw
    clock = SimpleNamespace(**vars(time))
    monkeypatch.setattr(runner, "time", clock)
    _add_job("digest", max_minutes = 60)

    def overrun(messages, context, thread):
        clock.monotonic = lambda: time.monotonic() + 3600
        return TurnFailed("timeout", "No answer within 3599 s.")

    script.reply = overrun
    _run_job(service, "digest")
    (notice,) = _texts(await _sent(fake, 0))
    limit = "No answer within its 60-minute time limit."
    assert notice.startswith(f"[claw] Job digest failed (timeout): {limit} To give it more time")
    beat = {"kind": "heartbeat", "timeoutS": 600}
    assert jobs.limit_reached(beat) == "No answer within its 10-minute time limit."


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


@pytest.mark.parametrize(
    "code, schedule, retry_s, used_tool, calls",
    [
        ("busy", "in 20m", 0.1, False, 3),
        ("connection", "in 20m", 0.1, True, 3),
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
    if used_tool:
        # Each try goes on from the steps taken, so the model never starts the job over.
        taken = [[m["role"] for m in call["messages"]].count("tool") for call in script.calls]
        assert taken == [0, 1, 2]
    assert store.recent_runs(job["id"])[0]["status"] == "failed"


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


@pytest.mark.parametrize("phase", ["model", "chat_turn", "generating", "nudge", "retry", "slot"])
async def test_stop_ends_a_run_in_every_phase_for_good(claw, monkeypatch, phase):
    service, script, fake = claw
    job = _add_job("digest", "every 1h")
    script.delay = 30
    if phase == "model":

        async def no_model(keeper):
            return {"ready": False, "loading": True, "model": None, "context": None}

        monkeypatch.setattr(ModelKeeper, "model_state", no_model)
    elif phase == "chat_turn":
        service.lane.turn_active = True
    elif phase == "nudge":
        script.delay = 0

        def first(messages, context, thread):
            script.delay = 30
            return "half the news"

        script.reply = first
    elif phase == "retry":
        script.delay, script.reply = 0, _answers(TurnFailed("busy", "Lost."))
    elif phase == "slot":
        service.config["jobs"]["max_parallel"] = 1
        _add_job("other")
        _run_job(service, "other")
        assert await _until(lambda: script.calls)
    _run_job(service, "digest")

    def last():
        return next(iter(store.recent_runs(job["id"], 1)), None) or {}

    calls = {"model": 0, "chat_turn": 0, "nudge": 2}.get(phase, 1)
    waits = phase in ("retry", "slot")
    ready = lambda: last().get("status") == ("queued" if waits else "running")  # noqa: E731
    assert await _until(lambda: ready() and len(script.calls) == calls)
    store.update_job(job["id"], nextRunAt = store.now_ms() - 1)
    (text,) = await _say(fake, "/stop digest")
    assert text.startswith("Stopped the current run of 'digest'. Next run ")
    assert await _until(lambda: job["id"] not in service.runner.tasks, 2)
    service.lane.turn_active = False
    assert last()["status"] == "stopped" and last()["errorCode"] is None
    fresh = store.get_job("digest")
    assert fresh["enabled"] and fresh["consecutiveFailures"] == 0
    assert fresh["nextRunAt"] > store.now_ms()
    if phase == "nudge":
        saved = studio_db.list_chat_messages(last()["threadId"])[-1]
        assert "half the news" in str(saved["content"])
    if phase == "slot":
        assert list(service.runner.slugs.values()) == ["other"]
    await service.stop()
    count = len(script.calls)
    await _start(service)
    await asyncio.sleep(0.3)
    assert len(script.calls) - count == (phase == "slot")
    assert len(store.recent_runs(job["id"])) == 1 and _texts(_messages(fake)) == [text]


async def test_stop_leaves_the_reply_and_other_jobs_and_says_what_runs(claw):
    service, script, fake = claw
    script.delay = 30
    assert await _say(fake, "/stop digest") == ["Error: No job named 'digest'. Jobs: none."]
    for name in ("digest", "watch"):
        _add_job(name)
        _run_job(service, name)
    assert await _until(lambda: len(script.calls) == 2)
    (text,) = await _say(fake, "/stop")
    assert text == "No reply to stop. Running now: digest, watch. Send /stop digest to stop it."
    fake.inject_text("write an essay")
    assert await _until(lambda: len(script.calls) == 3)
    await _say(fake, "/stop digest")
    assert await _until(lambda: list(service.runner.slugs.values()) == ["watch"])
    stopped = [_last_text(call["messages"]) for call in script.calls if call["cancel"].is_set()]
    assert len(stopped) == 1 and stopped[0].startswith('[Scheduled job "digest"')
    assert (await _say(fake, "/stop digest"))[0].startswith("Job 'digest' is not running now.")
    assert await _say(fake, "/stop") == ["[claw] Stopped."]
    (paused,) = await _say(fake, "/pause watch")
    assert paused.endswith("Its current run keeps going. /stop watch stops it.")

    def ask_the_agent():
        tools.activate(service.context("chat"))
        return tools.execute("job", {"action": "stop", "name": "watch"})

    assert await asyncio.to_thread(ask_the_agent) == "Stopped the current run of 'watch'."
    assert await _until(lambda: not service.runner.tasks)
    _run_job(service, "digest")
    assert await _until(lambda: len(script.calls) == 4)
    await _say(fake, "/delete digest")
    assert await _until(lambda: not service.runner.tasks)


@pytest.mark.parametrize("fails", [False, True])
async def test_a_stop_that_comes_as_the_run_ends(claw, monkeypatch, fails):
    service, script, fake = claw
    job = _add_job("digest")
    script.reply = _answers(TurnFailed("busy", "Lost.")) if fails else _reports("The news.")
    ending, go_on = asyncio.Event(), asyncio.Event()
    settle = runner.RunMirror.settle

    async def slow(self, *args, **kwargs):
        ending.set()
        await go_on.wait()
        await settle(self, *args, **kwargs)

    monkeypatch.setattr(runner.RunMirror, "settle", slow)
    _run_job(service, "digest")
    await asyncio.wait_for(ending.wait(), 10)
    stop = asyncio.create_task(service.runner.stop("digest"))
    await asyncio.sleep(0.2)
    go_on.set()
    said = await stop
    (run,) = store.recent_runs(job["id"])
    if fails:
        assert said.startswith("Stopped") and run["status"] == "stopped"
    else:
        assert "is not running" in said and run["status"] == "succeeded"
        assert "The news." in _texts(await _sent(fake, 0))[0]
