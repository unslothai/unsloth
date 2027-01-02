# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import conversation, delivery, engine, jobs, lane, models, runner
from core.claw import service as claw_service
from core.claw import store, tools, workspace
from core.claw.channels.base import Inbound
from core.claw.channels.telegram import TelegramError
from core.claw.engine import TurnFailed, TurnResult
from core.claw.lane import ChatLane
from core.claw.models import ModelKeeper
from core.claw.runner import JobRunner
from core.inference import external_provider, llama_cpp
from core.inference import tools as studio_tools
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

    async def __call__(self, app, **kwargs):
        messages, cancel = kwargs["messages"], kwargs["cancel_event"]
        context, extra = kwargs.get("claw_context"), kwargs.get("extra_fields") or {}
        call = {"messages": messages, "cancel": cancel, "extra": extra}
        call.update(tools = kwargs["tool_fields"], kind = context.kind if context else None)
        self.calls.append({**call, "thread_id": extra.get("thread_id")})
        for part in self.steps:
            if kwargs.get("on_text") and part.get("type") == "text":
                kwargs["on_text"](part["text"])
        until = time.monotonic() + self.delay
        while not cancel.is_set() and time.monotonic() < until:
            await asyncio.sleep(0.05)
        if cancel.is_set():
            raise TurnFailed("cancelled")
        token = tools.activate(context)
        try:
            text = self.reply(messages, context, extra.get("thread_id"))
        finally:
            tools.deactivate(token)
        if isinstance(text, TurnFailed) and text.code == "timeout":
            cancel.set()
        if isinstance(text, BaseException):
            raise text
        now = store.now_ms()
        return TurnResult(
            content = text,
            reasoning = "",
            model = "fake-model",
            checkpoint = "fake-model",
            steps = self.steps,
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
    state = {"ready": True, "loading": False, "model": "fake-model"}
    return {**state, "context": 32768, "vision": False}


@pytest_asyncio.fixture()
async def claw(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    config = claw_config.load_config()
    config["timezone"] = "Europe/Berlin"
    owner = {"owner_user_id": OWNER_ID, "owner_chat_id": OWNER_ID}
    config["telegram"].update(api_base = fake.base, **owner)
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


def _window(service, text: str):
    message = {"key": f"studio:{uuid.uuid4()}", "text": text, "sent_at": store.now_ms()}
    return service.receive(Inbound(channel = "studio", **message))


def _buttons(message: dict) -> list[str]:
    markup = message.get("reply_markup") or {}
    return [button["text"] for row in markup.get("inline_keyboard") or [] for button in row]


def _run_job(service, slug: str) -> None:
    store.update_job(store.get_job(slug)["id"], nextRunAt = store.now_ms() - 1)
    service.runner.wake.set()


async def _job_finished(service, slug: str, count: int) -> list[dict]:
    def finished():
        runs = [e for e in service.events.recent() if e["type"] == "job_run"]
        return [e for e in runs if e["job"] == slug and e["phase"] == "finished"]

    await _until(lambda: len(finished()) >= count, 15)
    return finished()


async def _run(service, slug: str, count: int) -> dict:
    _run_job(service, slug)
    return (await _job_finished(service, slug, count))[-1]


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


def _reports(message: str, **fields):
    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": message, "state": "", **fields})
        return "done"

    return reply


def _fail(monkeypatch, owner, name: str, *errors) -> None:
    real, left = getattr(owner, name), list(errors)

    def flaky(*args, **kwargs):
        if error := left.pop(0) if left else None:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, flaky)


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
    script.steps = [{"type": "text", "text": "All passed."}, {"type": "tool-call", **edit}]
    script.reply = _answers("**Hello** <you> & welcome")
    out = await _say(fake, "hi", count = 2)
    assert out == ["All passed.", "<b>Hello</b> &lt;you&gt; &amp; welcome"]
    assert _messages(fake)[0]["parse_mode"] == "HTML"
    (call,) = script.calls
    system, user = call["messages"][0], call["messages"][-1]
    assert system["role"] == "system" and "# SOUL.md" in system["content"]
    assert user["content"].endswith("\nhi") and "Europe/Berlin" in user["content"]
    assert call["tools"]["permission_mode"] == "off" and "python" in call["tools"]["enabled_tools"]
    saved = studio_db.list_chat_messages(_thread())
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert call["thread_id"] == _thread() and call["extra"]["user_message_id"] == saved[0]["id"]


async def test_stranger_and_group_messages_are_ignored(claw):
    service, script, fake = claw
    fake.inject_text("hello", from_id = STRANGER_ID)
    fake.inject_text("hello group", from_id = OWNER_ID, chat_id = -100)
    assert await _until(lambda: sum(e["type"] == "ignored" for e in service.events.recent()) == 2)
    assert await _say(fake, "hi") == ["ok"]
    assert len(_messages(fake)) == len(script.calls) == 1


@pytest.mark.parametrize(
    "failure, tries",
    [
        (TurnFailed("connection"), 2),
        (TurnFailed("failed"), 2),
        (TurnFailed("timeout"), 1),
        (asyncio.CancelledError(), 1),
    ],
)
async def test_a_failed_turn_is_retried_but_not_a_cut_one(claw, monkeypatch, failure, tries):
    _service, script, fake = claw
    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (0.1, 0.1))
    script.reply = _answers(failure, "alive")
    (text,) = await _say(fake, "research something huge")
    assert text == "alive" if tries == 2 else text.startswith("[Agent] ")
    assert len(script.calls) == tries
    assert await _say(fake, "are you there?") == ["alive"]


async def test_a_message_waits_once_for_a_model_then_says_so(claw, monkeypatch):
    _service, script, fake = claw

    async def none_loaded(keeper):
        return {"ready": False, "loading": False, "model": None, "context": None}

    monkeypatch.setattr(ModelKeeper, "model_state", none_loaded)
    monkeypatch.setattr(models, "MODEL_WAIT_S", 0.2)
    monkeypatch.setattr(lane, "RETRY_DELAYS_S", (0.05,) * 7)
    seq = len(fake.sent)
    fake.inject_text("hello")
    await _settled("failed")
    await _until(lambda: "Could not answer" in "".join(_texts(_messages(fake, seq))))
    await _outbox_empty()
    told = [text for text in _texts(_messages(fake, seq)) if "Could not answer" in text]
    assert len(told) == 1 and "No model became available" in told[0] and script.calls == []


def test_only_zero_turns_the_time_limit_of_a_job_off():
    limits = {"0": 0, "0.001": 60, "0.4 min": 60, "90": 5400, "inf": jobs.MAX_TIMEOUT_S}
    assert {value: jobs._run_limit_s(value) for value in limits} == limits
    for value in ("-5", "nan", "soon"):
        with pytest.raises(jobs.JobError):
            jobs._run_limit_s(value)


async def test_job_on_finding_policy_and_repeats(claw):
    service, script, fake = claw
    _add_job("price-watch", "every 1h", goal = "search", deliver = "on_finding")
    silent = await _run(service, "price-watch", 1)
    assert silent["outcome"] == "unreported" and not silent["delivered"]
    call, nudge = script.calls
    assert call["kind"] == "job" and "GOAL:\nsearch" in call["messages"][-1]["content"]
    assert "job" not in call["tools"]["enabled_tools"]
    assert "You did not call job_done" in nudge["messages"][-1]["content"]

    script.reply = _reports("", state = "up to 2e6", notify = False)
    await _run(service, "price-watch", 2)
    assert _messages(fake) == [] and store.get_job("price-watch")["state"] == "up to 2e6"
    script.reply = _reports("The price crossed 100!", state = "found")
    await _run(service, "price-watch", 3)
    (text,) = _texts(await _sent(fake, 0))
    assert "<b>price-watch</b>" in text and "The price crossed 100!" in text
    repeat = await _run(service, "price-watch", 4)
    assert repeat["outcome"] == "finding-repeat" and len(_messages(fake)) == 1


async def test_a_job_deleted_while_it_runs_leaves_no_folder(claw):
    service, script, _ = claw
    job, script.delay = _add_job("digest"), 1.0
    _run_job(service, "digest")
    assert await _until(lambda: script.calls)
    jobs.manage({"action": "delete", "name": "digest"}, "UTC")
    assert await _until(lambda: job["id"] not in service.runner.tasks)
    assert not (workspace.home() / "jobs" / "digest").exists()


async def test_nothing_is_kept_of_the_chats_of_a_deleted_job(claw):
    service, script, _ = claw
    script.reply = _reports("Fine.")
    kept, account = llama_cpp._LIVE_TOOL_TURNS, llama_cpp._sticky_key("x")[0]
    job, other = (_add_job(name, "every 1h") for name in ("digest", "other"))
    await _run(service, "digest", 1)
    await _run(service, "other", 1)
    script.delay = 1.0
    _run_job(service, "digest")
    assert await _until(lambda: len(script.calls) == 3)
    done, others, going = (call["thread_id"] for call in script.calls)
    for thread in (done, others, going):
        kept[account, thread] = {}
    jobs.manage({"action": "delete", "name": "digest"}, "UTC")
    assert (account, done) not in kept and studio_db.get_chat_thread(done) is None
    # The run that is still going puts its own back.
    kept[account, going] = {}
    assert await _until(lambda: job["id"] not in service.runner.tasks)
    assert (account, going) not in kept and studio_db.get_chat_thread(going) is None
    assert (account, others) in kept and studio_db.get_chat_thread(others)
    store.delete_job(other["id"])
    assert (account, others) not in kept


async def test_a_failing_job_alerts_once_then_runs_by_hand_while_paused(claw):
    service, script, fake = claw
    job = _add_job("digest", "daily 09:00", max_minutes = 60)
    assert job["timeoutS"] == 3600
    script.reply = _answers(TurnFailed("timeout", "No answer within 900 s."))
    for count in (1, 2):
        await _run(service, "digest", count)
    (notice,) = _texts(await _sent(fake, 0))
    assert notice.startswith("[Agent] Job digest failed (timeout)")

    jobs.manage({"action": "pause", "name": "digest"}, "UTC")
    with store.connect() as conn:
        conn.execute(
            "INSERT INTO claw_job_runs (id, job_id, source, status, created_at)"
            " VALUES ('scheduled', ?, 'schedule', 'queued', ?)",
            (job["id"], store.now_ms()),
        )
    service.runner.wake.set()
    assert await _until(lambda: not store.queued_runs())
    assert len(store.recent_runs(job["id"], 5)) == len(script.calls) == 2

    script.reply = _reports("Here is the news.")
    out = await _say(fake, "/run digest", count = 3, timeout = 20)
    assert "[Agent] Job digest is working again." in out and "Here is the news." in out[-1]
    assert not store.get_job("digest")["enabled"]


async def test_a_reached_token_limit_never_pauses_a_job(claw):
    from fastapi import HTTPException

    from core.claw.engine import _classify_http_error

    service, script, fake = claw
    job = _add_job("digest", "daily 09:00")
    detail = {
        "message": "Token limit reached: 9 of 5 tokens used today.",
        "code": "token_limit_reached",
    }
    failure = _classify_http_error(HTTPException(429, detail).detail)
    assert (failure.code, failure.transient) == ("token_limit", False)
    script.reply = _answers(failure)
    for count in range(1, 7):
        await _run(service, "digest", count)
    (notice,) = _texts(await _sent(fake, 0))
    assert notice.startswith("[Agent] Job digest failed (token_limit): Token limit reached")
    assert store.get_job("digest")["enabled"] and len(store.recent_runs(job["id"], 9)) == 6
    script.reply = _reports("Here is the news.")
    await _run(service, "digest", 7)
    assert store.get_job("digest")["consecutiveFailures"] == 0


async def test_heartbeat_needs_a_task_and_keeps_its_state(claw):
    service, script, fake = claw
    await _say(fake, "/heartbeat on")
    _run_job(service, "heartbeat")
    assert await _until(lambda: store.get_job("heartbeat")["nextRunAt"] > store.now_ms())
    assert script.calls == []

    workspace.heartbeat_add("Check the render")
    script.reply = _reports("", state = "Render at 40%.", notify = False)
    await _run(service, "heartbeat", 1)

    def finish(*args):
        tools.execute("heartbeat", {"action": "done", "task": "render"})
        return _reports("The render finished.")(*args)

    script.reply = finish
    seq = len(fake.sent)
    _run_job(service, "heartbeat")
    assert _texts(await _sent(fake, seq)) == ["The render finished."]
    assert workspace.heartbeat_tasks() == []
    first, second = (_last_text(call["messages"]) for call in script.calls)
    assert script.calls[0]["kind"] == "heartbeat" and "- Check the render" in first
    assert "PREVIOUS STATE:\nRender at 40%." in second


def _rewrites_list(
    old: str,
    new: str,
    then = None,
):
    def reply(*args):
        edits = [{"old_string": old, "new_string": new}]
        call = {"path": workspace.HEARTBEAT_FILE, "edits": edits}
        studio_tools.execute_tool("edit_file", call, session_id = workspace.session_id())
        return (then or _reports("", notify = False))(*args)

    return reply


def _ticks_off(*tasks: str, then = None):
    def reply(*args):
        for task in tasks:
            studio_tools.execute_tool("heartbeat", {"action": "done", "task": task})
        return (then or _reports("", notify = False))(*args)

    return reply


def _window_reports() -> list[tuple[str, str]]:
    rows = studio_db.list_chat_messages(_thread())
    rows = [((row["metadata"] or {}).get("claw") or {}, row["content"]) for row in rows]
    return [(m["delivery"]["kind"], c[0]["text"]) for m, c in rows if m.get("delivery")]


async def _heartbeat_with(fake, *tasks: str) -> None:
    await _say(fake, "/heartbeat on")
    for task in tasks:
        workspace.heartbeat_add(task)


async def _heartbeat_says(service, fake, count: int, sent: int) -> list[str]:
    seq = len(fake.sent)
    await _run(service, "heartbeat", count)
    if sent:
        await _sent(fake, seq, sent)
    await _outbox_empty()
    return [re.sub("</?code>", "", text) for text in _texts(_messages(fake, seq))]


async def test_the_owner_hears_what_a_heartbeat_took_off_the_list(claw):
    service, script, fake = claw
    tasks = ("Check the render", "Watch the disk", "Read the log", "Water the plants")
    await _heartbeat_with(fake, *tasks)

    script.reply = _ticks_off("Check the render")
    alone = "Taken off the heartbeat list: Check the render"
    assert await _heartbeat_says(service, fake, 1, 1) == [alone]

    script.reply = _ticks_off("Watch the disk", then = _reports("The disk is fine."))
    ended = ["The disk is fine.\n\nTaken off the heartbeat list: Watch the disk"]
    assert await _heartbeat_says(service, fake, 2, 1) == ended
    assert store.last_delivered_message(store.get_job("heartbeat")["id"]) == "The disk is fine."

    # The same finding again is not sent, the line is.
    workspace.heartbeat_add("Watch the disk")
    assert await _heartbeat_says(service, fake, 3, 1) == [ended[0].split("\n\n")[1]]

    script.reply = _rewrites_list("- [ ] Read the log", "- [ ] Read the log at noon")
    said = await _heartbeat_says(service, fake, 4, 1)
    assert said == ["Taken off the heartbeat list: Read the log"]

    script.reply = _rewrites_list("- [ ] Read the log at noon\n- [ ] Water the plants\n", "\n")
    (said,) = await _heartbeat_says(service, fake, 5, 1)
    assert said.startswith("Taken off the heartbeat list:")
    assert "Read the log at noon" in said and "Water the plants" in said
    assert workspace.heartbeat_tasks() == []
    await _until(lambda: len(_window_reports()) == 5)
    kinds, texts = zip(*_window_reports())
    assert kinds == ("note", "finding", "note", "note", "note")
    assert texts[0] == "Taken off the heartbeat list: `Check the render`"


async def test_what_the_owner_takes_off_or_a_heartbeat_puts_back_is_not_told(claw):
    service, script, fake = claw
    await _heartbeat_with(fake, "Check the render", "Watch the disk", "Read the log")

    def reply(*args):
        # The owner on the page, while the heartbeat works.
        page = workspace._read(workspace.HEARTBEAT_FILE)
        page = page.replace("- [ ] Check the render\n", "")
        workspace._write(workspace.HEARTBEAT_FILE, page)
        there, back = "- [ ] Read the log", "- [x] Read the log"
        _rewrites_list(there, back)(*args)
        assert workspace.heartbeat_tasks() == ["Watch the disk"]
        return _rewrites_list(back, there)(*args)

    script.reply = reply
    assert await _heartbeat_says(service, fake, 1, 0) == []
    assert workspace.heartbeat_tasks() == ["Watch the disk", "Read the log"]


async def test_a_failed_or_silent_heartbeat_and_the_line(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(runner, "RETRY_DELAYS_S", ())
    await _heartbeat_with(fake, "Check the render", "Watch the disk", "Read the log")

    def fails(*args):
        raise TurnFailed("The model stopped.")

    script.reply = _ticks_off("Check the render", then = fails)
    said = await _heartbeat_says(service, fake, 1, 2)
    assert said[-1] == "Taken off the heartbeat list: Check the render"
    assert "failed" in said[0] and len(said) == 2

    service.config["notify"] = {"telegram": False}
    script.reply = _ticks_off("Watch the disk")
    assert await _heartbeat_says(service, fake, 2, 0) == []
    await _until(lambda: _window_reports()[-1][0] == "note")
    assert _window_reports()[-1][1].endswith("`Watch the disk`")

    store.update_job(store.get_job("heartbeat")["id"], deliver = "never")
    before = len(_window_reports())
    script.reply = _ticks_off("Read the log")
    assert await _heartbeat_says(service, fake, 3, 0) == []
    assert len(_window_reports()) == before and workspace.taken_tasks() == []


async def test_the_line_shows_an_item_as_plain_text(claw):
    service, script, fake = claw
    task = "`Open` [this](https://a.example) /stop *now* <b>x</b> " + "long " * 60
    await _heartbeat_with(fake, task)
    script.reply = _ticks_off(task)
    seq = len(fake.sent)
    await _run(service, "heartbeat", 1)
    (out,) = await _sent(fake, seq)
    assert out["text"].count("<code>") == out["text"].count("</code>") == 1
    inside = out["text"].split("<code>")[1].split("</code>")[0]
    assert "[this](https://a.example) /stop *now* &lt;b&gt;x&lt;/b&gt; long" in inside
    assert len(inside) < 260 and inside.endswith("…")


async def test_quiet_hours_and_a_new_time_zone_move_the_schedule(claw):
    service, script, _fake = claw
    workspace.heartbeat_add("Check the render")
    _add_job("news", "daily 09:00")
    hour = store.local_time(store.now_ms(), "Europe/Berlin").hour
    start, end = f"{(hour - 1) % 24:02d}:00", f"{(hour + 2) % 24:02d}:00"

    async def apply(zone: str, **heartbeat) -> dict:
        config = claw_config.load_config()
        config["timezone"] = zone
        config["heartbeat"].update(enabled = True, every_minutes = 30, **heartbeat)
        claw_config.save_config(config)
        await service.apply_settings({"timezone": zone, "heartbeat": {}})
        return store.get_job("heartbeat")

    job = await apply("Europe/Berlin", quiet_start = start, quiet_end = end)
    assert store.local_time(job["nextRunAt"], "Europe/Berlin").strftime("%H:%M") == end
    _run_job(service, "heartbeat")
    await asyncio.sleep(0.5)
    assert script.calls == []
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
    await _settled("done")
    fake.fail_next["sendMessage"] = 0
    if re_paired:
        service.config["telegram"]["owner_chat_id"] = OWNER_ID + 1
        service.delivery.wake()
    else:
        await _say(fake, "/retry", count = 2)
    await _outbox_empty()
    assert _texts(fake.sent).count("the answer") == (0 if re_paired else 1)
    assert len(script.calls) == 1


async def test_failed_second_chunk_does_not_repeat_the_first(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(delivery, "OUTBOX_RETRY_S", 1e9)
    script.reply = _answers("\n\n".join(f"Paragraph {i}: " + "word " * 300 for i in range(6)))
    error = TelegramError("sendMessage", 502, "Bad Gateway")
    _fail(monkeypatch, service.telegram.client, "send_html_chunk", None, error)
    fake.inject_text("a long answer please")
    assert await _until(lambda: store.pending_outbox() and service.last_error, 30)
    assert store.pending_outbox()[0]["sent"] == 1
    service.delivery.wake()
    await _outbox_empty()
    text = "".join(_texts(fake.sent))
    assert [text.count(f"Paragraph {i}:") for i in range(6)] == [1] * 6


async def test_one_off_job_interrupted_by_a_restart_still_runs(claw):
    service, script, fake = claw
    job = _add_job("stretch")
    script.reply, script.delay = _reports("Time to stretch."), 30
    store.update_job(job["id"], schedule = {"kind": "once", "at": 0})
    _run_job(service, "stretch")
    assert await _until(lambda: script.calls, 20)
    assert store.get_job("stretch")["nextRunAt"] is None
    await service.stop()
    script.delay = 0
    await _start(service)
    await _sent(fake, 0, timeout = 30, predicate = lambda o: "Time to stretch." in str(_texts(o)))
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

    await service.stop()
    _fail(monkeypatch, service, "_prepare", OSError("out is not a directory"))
    with pytest.raises(OSError):
        await _start(service)
    assert not service.running and service.telegram is None
    await _start(other)
    assert other.running
    await other.stop()


async def test_messages_during_a_turn_are_merged_and_stay_before_new(claw):
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, *_: f"answer to {_last_text(messages)[-1:]}"
    old_thread = _thread()
    fake.inject_text("question A")
    assert await _until(lambda: service.lane.turn_active)
    for text in ("follow-up B", "follow-up C", "/new", "question D"):
        fake.inject_text(text)
    await _sent(fake, 0, timeout = 30, predicate = lambda o: "answer to D" in _texts(o))
    _first, second, last = (call["messages"] for call in script.calls)
    assert second[-2] == {"role": "assistant", "content": "answer to A"}
    assert "follow-up B" in second[-1]["content"] and "follow-up C" in second[-1]["content"]
    assert "follow-up" not in str(last) and _thread() != old_thread
    old, new = (_shown_branch(studio_db.list_chat_messages(t)) for t in (old_thread, _thread()))
    assert [m["role"] for m in old] == ["user", "assistant", "user", "user", "assistant"]
    assert "follow-up B" in str(old) and "'answer to C'" in str(old)
    assert "follow-up" not in str(new) and "'answer to D'" in str(new)


async def test_a_crash_in_a_turn_or_a_job_is_reported_and_retried(claw, monkeypatch):
    service, script, fake = claw
    script.reply = _answers("the answer")
    _fail(monkeypatch, ChatLane, "answer", RuntimeError("disk full"))
    (text,) = await _say(fake, "make a plot")
    assert text.startswith("[Agent] Internal error: disk full")
    await _settled("failed")
    await _say(fake, "/retry", timeout = 20, predicate = lambda o: "the answer" in _texts(o))
    roles = [m["role"] for m in studio_db.list_chat_messages(_thread())]
    assert roles.count("user") == 1

    job = _add_job("q", "daily 09:00")
    _fail(monkeypatch, JobRunner, "wait_model", RuntimeError("disk full"))
    assert (await _run(service, "q", 1))["status"] == "failed"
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
    assert len(_messages(fake)) == 1 and len(script.calls) == calls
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
    await service.retry()
    await _settled("done")


async def test_the_owners_stop_begins_nothing_that_waited(claw, monkeypatch):
    service, script, fake = claw
    service.config["jobs"]["max_parallel"] = 1
    script.delay = 30
    _add_job("going")
    _add_job("waits")
    _run_job(service, "going")
    assert await _until(lambda: len(script.calls) == 1)
    fake.inject_text("first")
    assert await _until(lambda: len(script.calls) == 2)
    _run_job(service, "waits")
    fake.inject_text("second")
    assert await _until(lambda: _inbound_statuses() == ["running", "queued"])
    await service.stop(disable = True)
    assert len(script.calls) == 2 and _inbound_statuses() == ["done", "queued"]
    (left,) = store.recent_runs(store.get_job("waits")["id"])
    assert left["status"] == "queued"
    # They are there for the next start.
    script.delay = 0
    await _start(service)
    assert await _until(lambda: len(script.calls) >= 4 and _inbound_statuses() == ["done", "done"])


@pytest.mark.parametrize("phase", ["model", "chat_turn", "generating", "nudge", "retry", "slot"])
async def test_stop_ends_a_run_in_every_phase_for_good(claw, monkeypatch, phase):
    service, script, fake = claw
    job = _add_job("digest", "every 1h")
    script.delay = 30

    async def no_model(keeper):
        return {"ready": False, "loading": True, "model": None, "context": None}

    def half_done(*_):
        script.delay = 30
        return "half the news"

    if phase == "model":
        monkeypatch.setattr(ModelKeeper, "model_state", no_model)
    elif phase == "chat_turn":
        service.lane.turn_active = True
    elif phase == "nudge":
        script.delay, script.reply = 0, half_done
    elif phase == "retry":
        script.delay, script.reply = 0, _answers(TurnFailed("busy", "Lost."))
    elif phase == "slot":
        service.config["jobs"]["max_parallel"] = 1
        _add_job("other")
        _run_job(service, "other")
        assert await _until(lambda: script.calls)
    _run_job(service, "digest")

    def last() -> dict:
        return next(iter(store.recent_runs(job["id"], 1)), {})

    calls = {"model": 0, "chat_turn": 0, "nudge": 2}.get(phase, 1)
    waiting = "queued" if phase in ("retry", "slot") else "running"
    assert await _until(lambda: last().get("status") == waiting and len(script.calls) == calls)
    store.update_job(job["id"], nextRunAt = store.now_ms() - 1)
    (text,) = await _say(fake, "/stop digest")
    assert await _until(lambda: job["id"] not in service.runner.tasks, 2)
    service.lane.turn_active = False
    assert last()["status"] == "stopped" and last()["errorCode"] is None
    fresh = store.get_job("digest")
    assert fresh["enabled"] and fresh["consecutiveFailures"] == 0
    assert fresh["nextRunAt"] > store.now_ms()
    if phase == "nudge":
        assert "half the news" in str(studio_db.list_chat_messages(last()["threadId"])[-1])
    # Once Telegram knows that /stop was read, a restart does not get it again.
    assert await _until(lambda: not fake._updates)
    await service.stop()
    count = len(script.calls)
    await _start(service)
    assert await _until(lambda: len(script.calls) - count == (phase == "slot"))
    await asyncio.sleep(0.3)
    assert len(script.calls) - count == (phase == "slot")
    assert len(store.recent_runs(job["id"])) == 1 and _texts(_messages(fake)) == [text]


async def test_stop_leaves_the_reply_and_other_jobs_and_says_what_runs(claw):
    service, script, fake = claw
    script.delay = 30
    assert (await _say(fake, "/bogus"))[0].startswith("Unknown command /bogus")
    assert await _say(fake, "/stop digest") == ["Error: No job named 'digest'. Jobs: none."]
    for name in ("digest", "watch"):
        _add_job(name)
        _run_job(service, name)
    assert await _until(lambda: len(script.calls) == 2)
    assert "Running now: digest, watch." in (await _say(fake, "/stop"))[0]
    assert "digest" in (await _say(fake, "/jobs"))[0]
    fake.inject_text("write an essay")
    assert await _until(lambda: len(script.calls) == 3)
    await _say(fake, "/stop digest")
    assert await _until(lambda: list(service.runner.slugs.values()) == ["watch"])
    (stopped,) = [call for call in script.calls if call["cancel"].is_set()]
    assert _last_text(stopped["messages"]).startswith('[Scheduled job "digest"')
    assert await _say(fake, "/stop") == ["[Agent] Stopped."]
    await _say(fake, "/pause watch")
    assert service.runner.tasks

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


async def _send_in_window(service, text: str) -> None:
    key = f"studio:{uuid.uuid4()}"
    await service.receive(Inbound(channel = "studio", key = key, text = text, sent_at = store.now_ms()))
    over = ("done", "answered", "failed")
    assert await _until(lambda: store.inbound_by_key(key)["status"] in over, timeout = 60)


async def test_a_memory_change_leaves_the_sent_prompt_as_it_was(claw):
    service, script, _ = claw
    workspace._write("USER.md", "- Home address: Tulpstraat 14\n")
    await _send_in_window(service, "Hello")
    workspace._write("USER.md", "- Home address: Kanaalweg 82\n")
    await _send_in_window(service, "And now?")
    await _send_in_window(service, "Thanks")
    first, second, third = (call["messages"] for call in script.calls[-3:])
    assert "Tulpstraat 14" in first[0]["content"]
    assert second[: len(first)] == first and third[: len(second)] == second
    # The line as it is in the file, so that it can be copied into the next edit.
    assert "Now in USER.md:\n- Home address: Kanaalweg 82\n]" in second[-1]["content"]
    assert "Kanaalweg" not in third[-1]["content"]
    service.conversation.new_thread()
    await _send_in_window(service, "A new day")
    system = script.calls[-1]["messages"][0]["content"]
    assert "Kanaalweg 82" in system and "Tulpstraat" not in system


@pytest.mark.parametrize("dropped", [4, 0])
async def test_a_compaction_brings_the_memory_up_to_date(claw, dropped):
    service, script, _ = claw
    await _send_in_window(service, "Hello")
    workspace._write("USER.md", "- Home address: Kanaalweg 82\n")
    cut = {"boundary_messages": dropped, "boundary_anchor": "x", "boundary_thoughts": 2}
    with studio_db.connection() as conn:
        conn.execute(
            "UPDATE chat_messages SET metadata_json ="
            " json_set(metadata_json, '$.contextTruncation', json(?)) WHERE role = 'assistant'",
            (json.dumps(cut),),
        )
    await _send_in_window(service, "And now?")
    messages = script.calls[-1]["messages"]
    # Only thoughts left the prompt: its start stays, and the change comes with the message.
    shown = [part for part in (0, -1) if "Kanaalweg 82" in messages[part]["content"]]
    assert shown == ([0] if dropped else [-1])


async def test_the_owners_earlier_words_come_with_a_question(claw):
    service, script, _ = claw
    await _send_in_window(service, "My cat Biscuit slept on the laptop again.")
    await _send_in_window(service, "The plumber comes on Monday.")
    service.conversation.new_thread()
    await _send_in_window(service, "What is my cat called?")
    asked = script.calls[-1]["messages"]
    assert "Biscuit" in asked[-1]["content"] and "plumber" not in asked[-1]["content"]
    await _send_in_window(service, "Is the cat asleep?")
    assert script.calls[-1]["messages"][: len(asked)] == asked
    assert "Biscuit" not in script.calls[-1]["messages"][-1]["content"]


async def test_a_night_of_reports_leaves_room_for_the_question(claw):
    from core.claw import fit, prompt

    service, _, _ = claw
    await _send_in_window(service, "Good night")
    thread = store.get_state("thread_id")
    for number in range(60):
        item = {
            "id": uuid.uuid4().hex,
            "kind": "finding",
            "job": "disk",
            "jobKind": "job",
            "at": number,
        }
        service.conversation.write_delivery(
            thread, {**item, "text": f"Report {number}: " + "x " * 200}
        )
    await _send_in_window(service, "Anything new?")
    short = prompt.history_messages(thread, window = 8192)[-2]["content"]
    assert len(short) < fit.away_chars(8192) + 1000
    assert "Report 59:" in short and "Report 0:" not in short and short.endswith("Anything new?")
    assert "earlier reports (disk)" in short
    assert "Report 0:" in prompt.history_messages(thread)[-2]["content"]


@pytest.mark.parametrize("window, most", [(4096, 1700), (8192, 3400), (131072, 8200), (None, 8200)])
async def test_a_long_job_state_leaves_room_for_the_run(claw, window, most):
    jobs.manage(
        {"action": "add", "name": "disks", "schedule": "daily 09:00", "goal": "Look."}, "UTC"
    )
    state = "first line\n" + "- machine 12 was fine\n" * 600 + "last line"
    job = store.update_job(store.get_job("disks")["id"], state = state)
    shown = jobs.run_user_message(job, store.now_ms(), None, None, window)
    state = shown.split("PREVIOUS STATE:\n")[1].split("\n\nJOB DIRECTORY")[0]
    assert len(state) < most + 250 and "first line" in state and "last line" in state


async def test_the_record_of_a_chat_quotes_only_the_owner(tmp_path):
    from core.inference import checkpoint

    said = "[Thu 2026-12-24 06:10 Europe/Berlin (UTC+01:00); first message]\nThe plumber comes on 14 March."
    note = "[Your memory files have changed since you were shown them.\nNow in USER.md:\n- Tea\n]"
    turns = [
        {"role": "user", "content": f"{note}\n\n{said}"},
        {"role": "assistant", "content": "Ok"},
    ]
    assert checkpoint.carried_forward_items(turns) == [f"{note}\n\n{said}"]
    token = tools.activate(tools.ClawContext("chat", str(tmp_path), False, "UTC"))
    try:
        assert checkpoint.carried_forward_items(turns) == [said]
    finally:
        tools.deactivate(token)


async def test_a_corrected_or_forgotten_fact_is_not_brought_back(claw):
    service, script, _ = claw
    await _send_in_window(service, "My home address is Tulpstraat 14 in Delft.")
    await _send_in_window(service, "The phone number of my sister is 06-55512347.")
    workspace._write("USER.md", "- Home address: Tulpstraat 14, Delft\n- Sister: 06-55512347\n")
    await _send_in_window(service, "I moved, my home address is Kanaalweg 82 in Utrecht now.")
    await _send_in_window(
        service, "Please forget the phone number of my sister, I do not want it here."
    )
    workspace._write("USER.md", "- Home address: Kanaalweg 82, Utrecht\n")
    service.conversation.new_thread()
    await _send_in_window(service, "What is my home address?")
    asked = script.calls[-1]["messages"][-1]["content"]
    assert "Kanaalweg" in asked and "Tulpstraat" not in asked
    await _send_in_window(service, "What is the phone number of my sister?")
    assert "55512347" not in script.calls[-1]["messages"][-1]["content"]


async def test_a_note_lost_by_mistake_does_not_hide_the_newest_word(claw):
    service, script, _ = claw
    await _send_in_window(service, "The appointment with the notary is on Thursday at 14:40.")
    await _send_in_window(service, "The appointment with the notary is on Friday at 9:05.")
    workspace._write("USER.md", "- Notary: Friday at 9:05\n")
    await _send_in_window(service, "Thanks.")
    workspace._write("USER.md", "- Spare key: Annelies\n")
    service.conversation.new_thread()
    await _send_in_window(service, "When is my appointment with the notary?")
    service.conversation.new_thread()
    await _send_in_window(service, "When is my appointment with the notary?")
    asked = script.calls[-1]["messages"][-1]["content"]
    assert asked.index("Thursday") < asked.index("Friday") < asked.index("the one said later holds")


async def test_a_question_does_not_put_an_earlier_word_over_a_later_one(claw):
    from core.inference.tools import execute_tool

    service, _, _ = claw
    thursday, friday = "- Date: Thursday\n- Time: 14:40", "- Date: Friday\n- Time: 09:05"

    def edit(
        said,
        old,
        new,
        times = 1,
    ):
        token = tools.activate(context := service.context("chat"))
        context.said = said
        try:
            args = {"path": "MEMORY.md", "edits": [{"old_string": old, "new_string": new}]}
            for _ in range(times):
                result = execute_tool("edit_file", args, session_id = workspace.session_id())
            return result
        finally:
            tools.deactivate(token)

    await _send_in_window(service, "The appointment with the notary is on Thursday at 14:40.")
    await _send_in_window(service, "The notary called again: it is Friday at 9:05.")
    service.conversation.new_thread()
    await _send_in_window(service, "Our house number is 27 B.")
    # Thursday was never in a memory file: only the conversations know that it is older.
    workspace._write("MEMORY.md", f"# Memory\n\n{friday}\n")
    refused = edit("When is my appointment with the notary?", friday, thursday)
    assert refused.startswith("Error: nothing was changed.") and "Friday" in refused
    assert "Thursday" not in workspace._read("MEMORY.md")
    assert edit("Put back the day it was before.", friday, thursday, 2).startswith("Edited")
    workspace._write("MEMORY.md", f"# Memory\n\n{friday}\n")
    assert edit("When is it?", "Friday", "Friday, 2026-12-25").startswith("Edited")
    assert edit("So it is Thursday after all.", "Friday, 2026-12-25", "Thursday").startswith(
        "Edited"
    )


async def test_a_small_window_reads_its_memory_anew(claw, monkeypatch):
    service, script, _ = claw

    async def small(keeper):
        return {**await model_ready(keeper), "context": 8192}

    monkeypatch.setattr(ModelKeeper, "model_state", small)
    workspace._write("USER.md", "- Home address: Tulpstraat 14\n")
    await _send_in_window(service, "Hello")
    workspace._write("USER.md", "- Home address: Kanaalweg 82\n")
    await _send_in_window(service, "Hello again")
    messages = script.calls[-1]["messages"]
    assert "Kanaalweg" in messages[0]["content"] and "Kanaalweg" not in messages[-1]["content"]


async def test_a_new_job_keeps_its_state_when_the_deleted_one_of_its_name_ends(claw):
    service, script, _ = claw
    old = _add_job("digest", goal = "Old goal.")
    going, go_on = threading.Event(), threading.Event()

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": False, "message": "", "state": "old state"})
        return "done"

    async def slow(app, **kwargs):
        going.set()
        await asyncio.to_thread(go_on.wait, 10)
        return await run_turn(app, **kwargs)

    run_turn, script.reply = engine.run_turn, reply
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "run_turn", slow)
        # The stop that a deletion brings would end the run before it writes.
        patch.setattr(service.runner, "cancel_run", lambda job_id: True)
        _run_job(service, "digest")
        assert await _until(going.is_set)
        jobs.manage({"action": "delete", "name": "digest"}, "UTC")
        new = _add_job("digest", goal = "New goal.")
        store.update_job(new["id"], state = "new state")
        go_on.set()
        assert await _until(lambda: old["id"] not in service.runner.tasks)
    left = store.get_job("digest")
    assert left["id"] == new["id"] != old["id"]
    assert (left["goal"], left["state"]) == ("New goal.", "new state")


@pytest.mark.parametrize("window, lines", [(4096, 300), (131072, 900), (131072, 20)])
async def test_a_run_can_read_the_state_that_was_cut_in_its_brief(claw, window, lines):
    job = _add_job("disks")
    state = "\n".join(f"- machine {n} was fine" for n in range(lines))
    goal = "\n".join(f"- look at disk {n}" for n in range(min(lines, 400)))
    job = store.update_job(job["id"], goal = goal, state = state)
    copy = Path(workspace.workspace_dir()) / "jobs" / "disks" / "STATE.md"
    copy.parent.mkdir(parents = True, exist_ok = True)
    copy.write_text("from an earlier run")
    shown = jobs.run_user_message(job, store.now_ms(), None, None, window)
    if lines == 20:
        assert state in shown and "for the rest" not in shown and not copy.exists()
    else:
        assert state not in shown and "Read jobs/disks/STATE.md for the rest." in shown
        assert copy.read_text().strip() == state
    # 400 lines are what a goal may be long: only the small window cuts it.
    cut = window == 4096
    assert (goal in shown) != cut and ("Read jobs/disks/GOAL.md for the rest." in shown) == cut
    assert not cut or copy.with_name("GOAL.md").read_text().strip() == goal
