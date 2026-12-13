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
from core.claw import service as claw_service
from core.claw import store, tools, workspace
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
        self.gate_cancelled = True
        self.finish_reason = None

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
            }
        )
        if self.gate_cancelled and cancel_event.is_set():
            # Studio's lifecycle gate raises CancelledError when the request's event is already set.
            raise asyncio.CancelledError()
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
            steps = [],
            reasoning_durations = [],
            replay = {},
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
    monkeypatch.setattr(claw_service, "run_turn", script)

    async def ready(self):
        return {
            "ready": True,
            "loading": False,
            "model": "fake-model",
            "context": 32768,
            "vision": False,
        }

    monkeypatch.setattr(claw_service.ClawService, "model_state", ready)
    service = claw_service.ClawService(None)
    queue = service.subscribe()
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    try:
        yield service, script, fake
    finally:
        service.unsubscribe(queue)
        await service.stop()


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

    thread = store.get_state(claw_service.THREAD_STATE_KEY)
    roles = [m["role"] for m in studio_db.list_chat_messages(thread)]
    assert roles == ["user", "assistant"]


@pytest.mark.asyncio
async def test_stranger_and_group_messages_are_ignored(claw):
    service, script, fake = claw
    fake.inject_text("hello", from_id = STRANGER_ID)
    fake.inject_text("hello group", from_id = OWNER_ID, chat_id = -100)
    await asyncio.sleep(1.5)
    assert [m for m in fake.sent if m["method"] != "sendChatAction"] == []
    assert script.calls == []
    assert service.strangers == 2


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

    thread = store.get_state(claw_service.THREAD_STATE_KEY)
    branch = _shown_branch(studio_db.list_chat_messages(thread))
    assert [m["role"] for m in branch] == ["user", "assistant", "user", "user", "assistant"]


@pytest.mark.asyncio
async def test_transient_failure_is_retried(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(claw_service, "RETRY_DELAYS_S", (0.1, 0.1))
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
async def test_permanent_failure_notice_then_retry(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: TurnFailed("failed", "template error")
    fake.inject_text("hello")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("[claw] Could not answer (failed): template error")
    assert out[0].get("parse_mode") is None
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
    service._jobs_wake.set()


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
            for e in service.recent_events()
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
        assert context.kind == "heartbeat" and "1. Check the render" in messages[-1]["content"]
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
async def test_a_dead_loop_is_restarted(claw):
    service, script, fake = claw
    lane = next(task for task in service._tasks if task.get_name() == "claw-lane")
    lane.cancel()
    await asyncio.sleep(0.1)
    service._revive_loops()
    revived = next(task for task in service._tasks if task.get_name() == "claw-lane")
    assert revived is not lane and not revived.done()
    fake.inject_text("hello again")
    out = await _sent(fake, 0)
    assert _texts(out) == ["ok"]


@pytest.mark.asyncio
async def test_mid_turn_message_is_acknowledged_once_and_status_shows_work(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(claw_service, "ACK_AFTER_S", 0.2)
    monkeypatch.setattr(claw_service, "LONG_TURN_NOTICE_S", 0.3)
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
    assert any(t.startswith("Working on a reply for 0 min") for t in texts)
    assert not any("Still working" in t for t in texts)  # progress notices are opt-in
    assert texts.count("done") == 2


@pytest.mark.asyncio
async def test_no_claw_limits_and_a_cut_reply_says_so(claw):
    service, script, fake = claw
    script.finish_reason = "length"
    script.reply = lambda messages, context, thread: "partial answer"
    fake.inject_text("write forever")
    out = await _sent(fake, 0)
    # Length and context follow Studio's settings; the claw adds no caps of its own.
    assert "max_tokens" not in script.calls[0]["extra"]
    assert "cut off" in out[0]["text"]


@pytest.mark.asyncio
async def test_a_new_owner_gets_a_new_thread(claw):
    service, script, fake = claw
    fake.inject_text("hi")
    await _sent(fake, 0)
    first = store.get_state(claw_service.THREAD_STATE_KEY)
    store.set_state(claw_service.THREAD_OWNER_KEY, 424242)
    seq = len(fake.sent)
    fake.inject_text("hi again")
    await _sent(fake, seq)
    assert store.get_state(claw_service.THREAD_STATE_KEY) != first
    history = script.calls[-1]["messages"][1:]
    assert len(history) == 1 and history[0]["content"].endswith("hi again")


@pytest.mark.asyncio
async def test_context_command_counts_like_the_ui_and_falls_back(claw, monkeypatch):
    service, script, fake = claw
    fake.inject_text("hi")
    await _sent(fake, 0)
    while service._turn_active:
        await asyncio.sleep(0.05)
    counted = []

    async def fake_count(self, body, context):
        # In-process, with the claw's own tools active for the count.
        from core.claw import tools as claw_tools

        token = claw_tools.activate(context)
        try:
            counted.append((body, [t["function"]["name"] for t in claw_tools.offered()]))
        finally:
            claw_tools.deactivate(token)
        return 200, {
            "input_tokens": 23456,
            "breakdown": {
                "system": 3100,
                "tools": 6200,
                "messages": 14156,
                "tool_names": ["a", "b"],
            },
        }

    monkeypatch.setattr(claw_service.ClawService, "_count_tokens", fake_count)
    seq = len(fake.sent)
    fake.inject_text("/context")
    out = await _sent(fake, seq)
    text = out[0]["text"]
    assert text.startswith("Context: 23.5k of 32.8k tokens (71%)")
    assert (
        "Tool definitions: 6.2k (2 tools)" in text
        and "Conversation: 14.2k (2 messages since /new)" in text
    )
    body, claw_tool_names = counted[-1]
    assert (
        body["breakdown"] is True
        and body["messages"][0]["role"] == "system"
        and body["enabled_tools"]
    )
    assert "send_file" in claw_tool_names

    async def refused_count(self, body, context):
        # What Studio's count route raises for a conversation with images in it.
        return 503, "Cannot count tokens for messages containing images."

    monkeypatch.setattr(claw_service.ClawService, "_count_tokens", refused_count)
    seq = len(fake.sent)
    fake.inject_text("/context")
    out = await _sent(fake, seq)
    assert out[0]["text"].startswith("Context after the last reply:")
    assert (
        "Studio could not count it now: Cannot count tokens for messages containing images"
        in out[0]["text"]
    )


@pytest.mark.asyncio
async def test_help_lists_every_command(claw):
    service, script, fake = claw
    fake.inject_text("/help")
    out = await _sent(fake, 0)
    for command in (
        "/help",
        "/status",
        "/context",
        "/jobs",
        "/run",
        "/heartbeat",
        "/model",
        "/stop",
        "/retry",
        "/new",
    ):
        assert command in out[0]["text"]


@pytest.mark.asyncio
async def test_undelivered_reply_is_kept_and_resent_without_rerunning(claw, monkeypatch):
    """A reply Telegram refused to take is not lost and does not run the model again."""
    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: "the answer"
    fake.fail_next["sendMessage"] = 20  # beyond the client's own retries
    fake.inject_text("question")

    outbox = await _wait_queued(service)
    assert [row["payload"]["chunks"] for row in outbox] == [["the answer"]]
    assert await _wait_status(["answered"]) == ["answered"]
    fake.fail_next["sendMessage"] = 0
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq, count = 2)
    texts = _texts(out)
    assert "the answer" in texts and any(
        t.startswith("Resent 1 undelivered message") for t in texts
    )
    assert len(script.calls) == 1  # delivered from the saved reply, not generated again
    assert store.outbox_count() == 0
    with store.connect() as conn:
        assert [r["status"] for r in conn.execute("SELECT status FROM claw_inbound")] == ["done"]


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


@pytest.mark.asyncio
async def test_misspelled_delete_deletes_nothing(claw):
    service, script, fake = claw
    from core.claw import jobs

    jobs.manage({"action": "add", "name": "price-watch", "schedule": "every 1h", "goal": "x"}, "UTC")
    fake.inject_text("/delete colatz")
    out = await _sent(fake, 0)
    assert "Did you mean 'price-watch'?" in out[0]["text"]
    assert store.get_job("price-watch") is not None


async def _wait_queued(service, timeout: float = 30.0) -> list[dict]:
    """Until a send attempt has given up and left the message in the outbox."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        outbox = store.pending_outbox()
        if outbox and service.last_error and not service._outbox_lock.locked():
            return outbox
        await asyncio.sleep(0.05)
    return store.pending_outbox()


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
async def test_failed_second_chunk_does_not_repeat_the_first(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    long_reply = "\n\n".join(f"Paragraph {i}: " + "word " * 300 for i in range(6))
    script.reply = lambda messages, context, thread: long_reply
    real = service.client.send_html_chunk
    calls = {"n": 0}

    async def flaky(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        calls["n"] += 1
        if calls["n"] == 2:
            raise TelegramError("sendMessage", 502, "Bad Gateway")
        return await real(chat_id, chunk, reply_to = reply_to)

    monkeypatch.setattr(service.client, "send_html_chunk", flaky)
    fake.inject_text("a long answer please")
    entry = (await _wait_queued(service))[0]["payload"]
    assert entry["chunks_sent"] == 1 and len(entry["chunks"]) >= 2
    outcomes = await service.flush_outbox()
    assert list(outcomes.values()) == ["sent"]
    text = "".join(_texts(fake.sent))
    for i in range(6):
        assert text.count(f"Paragraph {i}:") == 1
    assert await _wait_status(["done"]) == ["done"]
    assert len(script.calls) == 1


@pytest.mark.asyncio
async def test_queued_reply_is_not_sent_after_re_pairing(claw, monkeypatch):
    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: "for the first owner"
    fake.fail_next["sendMessage"] = 20
    fake.inject_text("question")
    await _wait_queued(service)
    fake.fail_next["sendMessage"] = 0
    service.config["telegram"]["owner_chat_id"] = OWNER_ID + 1  # paired with someone else since
    outcomes = await service.flush_outbox()
    assert list(outcomes.values()) == ["dropped"]
    assert "for the first owner" not in _texts(fake.sent)
    assert store.outbox_count() == 0
    assert await _wait_status(["skipped"]) == ["skipped"]


@pytest.mark.asyncio
async def test_reply_interrupted_during_sending_goes_out_after_restart(claw, monkeypatch):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: "the answer"
    blocked = asyncio.Event()

    async def hang(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        blocked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(service.client, "send_html_chunk", hang)
    fake.inject_text("question")
    await asyncio.wait_for(blocked.wait(), 20)
    await service.stop()
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    await _sent(fake, 0, timeout = 40, predicate = lambda out: "the answer" in _texts(out))
    assert _texts(fake.sent).count("the answer") == 1
    assert len(script.calls) == 1
    assert await _wait_status(["done"]) == ["done"]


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
    ok, error = await service._load_model("unsloth/other-GGUF:Q4_K_M")
    assert not ok and "out of memory" in error
    assert service.config.get("model") == before


@pytest.mark.asyncio
async def test_context_reads_the_count_routes_json_response(claw, monkeypatch):
    """Studio's count route answers with a JSONResponse, as the UI receives it."""
    from starlette.responses import JSONResponse

    import routes.inference as inference_routes

    service, script, fake = claw

    async def count(
        payload,
        current_subject = None,
        request = None,
        via_api_key = False,
    ):
        breakdown = {"system": 1000, "tools": 2000, "messages": 500, "tool_names": ["send_file"]}
        return JSONResponse(content = {"input_tokens": 3500, "breakdown": breakdown})

    monkeypatch.setattr(inference_routes, "chat_count_tokens", count)
    fake.inject_text("/context")
    out = await _sent(fake, 0)
    assert out[0]["text"].startswith("Context: 3.5k of 32.8k tokens")
    assert "Tool definitions: 2.0k (1 tools)" in out[0]["text"]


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

    async def hang(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        blocked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(service.client, "send_html_chunk", hang)
    fake.inject_text("first question")
    await asyncio.wait_for(blocked.wait(), 20)
    fake.inject_text("second question")
    deadline = time.time() + 10
    while time.time() < deadline and len(store.queued_inbound(service.bot_id, OWNER_ID)) < 1:
        await asyncio.sleep(0.05)
    await service.stop()
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(fake, 0, timeout = 40, predicate = lambda o: "second answer" in _texts(o))
    texts = _texts(out)
    assert texts.count("first answer") == 1 and texts.count("second answer") == 1
    assert len(script.calls) == 2
    assert await _wait_status(["done", "done"]) == ["done", "done"]


@pytest.mark.asyncio
async def test_reply_saved_but_not_queued_before_a_stop_is_answered_once(claw, monkeypatch):
    """Stopped after the reply was saved in Studio but before it was queued: the next start
    answers again (the new reply becomes a sibling of the old), sends it once with its file,
    and never says "Nothing to answer"."""
    import threading as _threading

    service, script, fake = claw

    def reply(messages, context, thread):
        Path(context.workspace, "out", "plot.txt").write_text("data")
        assert "Queued" in tools.execute("send_file", {"path": "out/plot.txt"})
        return "here is the plot"

    script.reply = reply
    reached, release = _threading.Event(), _threading.Event()
    real_record = store.record_answer

    def stuck(ids, entry):
        reached.set()
        release.wait(30)  # the process "dies" here: nothing is recorded

    monkeypatch.setattr(store, "record_answer", stuck)
    fake.inject_text("plot it")
    deadline = time.time() + 20
    while not reached.is_set() and time.time() < deadline:
        await asyncio.sleep(0.05)
    await service.stop()
    release.set()
    monkeypatch.setattr(store, "record_answer", real_record)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(
        fake, 0, timeout = 20, predicate = lambda o: any(m["method"] == "sendDocument" for m in o)
    )
    assert _texts(out).count("here is the plot") == 1
    assert [m["method"] for m in out].count("sendDocument") == 1
    assert not any("Nothing to answer" in t for t in _texts(fake.sent))
    assert len(script.calls) == 2
    assert await _wait_status(["done"]) == ["done"]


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
    service._jobs_wake.set()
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
    deadline = time.time() + 10  # recorded right after Telegram accepts the message
    while time.time() < deadline and not store.last_run(job["id"])["delivered"]:
        await asyncio.sleep(0.05)
    assert store.last_run(job["id"])["delivered"] is True


@pytest.mark.asyncio
async def test_job_message_sent_after_an_outage_is_marked_delivered(claw, monkeypatch):
    from core.claw import jobs

    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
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

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "Here is the news."})
        return "done"

    script.reply = reply
    fake.fail_next["sendMessage"] = 20
    jobs.manage({"action": "run", "name": "digest"}, "UTC")
    service._jobs_wake.set()
    await _wait_queued(service)
    job_id = store.get_job("digest")["id"]
    assert store.last_run(job_id)["delivered"] is False
    fake.fail_next["sendMessage"] = 0
    await service.flush_outbox()
    assert any("Here is the news." in t for t in _texts(fake.sent))
    assert store.last_run(job_id)["delivered"] is True


@pytest.mark.asyncio
async def test_failed_caption_overflow_does_not_upload_the_file_again(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    caption = "A long caption. " * 120  # past Telegram's 1024-character caption limit

    def reply(messages, context, thread):
        Path(context.workspace, "out", "notes.txt").write_text("notes")
        tools.execute("send_file", {"path": "out/notes.txt", "caption": caption})
        return "sent"

    script.reply = reply
    real = service.client.send_html_chunk
    calls = {"n": 0}

    async def flaky(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        calls["n"] += 1
        if calls["n"] == 2:  # the first chunk of the caption overflow, after the reply text
            raise TelegramError("sendMessage", 502, "Bad Gateway")
        return await real(chat_id, chunk, reply_to = reply_to)

    monkeypatch.setattr(service.client, "send_html_chunk", flaky)
    fake.inject_text("send the notes")
    entry = (await _wait_queued(service))[0]["payload"]
    assert entry["files"][0]["sent"] and entry["files"][0]["overflow"]
    assert list((await service.flush_outbox()).values()) == ["sent"]
    assert [m["method"] for m in fake.sent].count("sendDocument") == 1
    assert "A long caption." in "".join(
        _texts([m for m in fake.sent if m["method"] == "sendMessage"])
    )


@pytest.mark.asyncio
async def test_refused_job_message_does_not_silence_the_next_finding(claw, monkeypatch):
    from core.claw import jobs
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    jobs.manage(
        {
            "action": "add",
            "name": "arxiv",
            "schedule": "daily 09:00",
            "goal": "x",
            "deliver": "always",
        },
        "UTC",
    )

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": "New paper on a faster attention kernel."})
        return "done"

    script.reply = reply
    real = service.client.send_html_chunk

    async def refuse(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        raise TelegramError("sendMessage", 400, "Bad Request: can't parse entities")

    monkeypatch.setattr(service.client, "send_html_chunk", refuse)
    fake.inject_text("/run arxiv")
    await _sent(fake, 0, timeout = 20, predicate = lambda o: any("refused" in t for t in _texts(o)))
    assert store.last_delivered_message(store.get_job("arxiv")["id"]) is None
    monkeypatch.setattr(service.client, "send_html_chunk", real)
    seq = len(fake.sent)
    fake.inject_text("/run arxiv")
    out = await _sent(
        fake, seq, timeout = 20, predicate = lambda o: any("attention kernel" in t for t in _texts(o))
    )
    assert any("attention kernel" in t for t in _texts(out))


@pytest.mark.asyncio
async def test_stop_ends_background_work(claw):
    service, script, fake = claw
    started = asyncio.Event()

    async def hangs():
        started.set()
        await asyncio.Event().wait()

    service._spawn(hangs(), "claw-test")
    await started.wait()
    (task,) = [t for t in service._background if t.get_name() == "claw-test"]
    await service.stop()
    assert task.cancelled()


@pytest.mark.asyncio
async def test_wholly_refused_reply_is_reported_and_not_retried(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    script.reply = lambda messages, context, thread: "the answer"

    async def refuse(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        raise TelegramError("sendMessage", 400, "Bad Request: message is too long")

    monkeypatch.setattr(service.client, "send_html_chunk", refuse)
    fake.inject_text("question")
    out = await _sent(fake, 0, predicate = lambda o: "refused" in (o[-1].get("text") or ""))
    assert out[-1]["text"].startswith("[claw] Telegram refused a reply")
    assert "Ask again" in out[-1]["text"] and "/retry" not in out[-1]["text"]
    assert await _wait_status(["skipped"]) == ["skipped"]
    assert store.outbox_count() == 0


@pytest.mark.asyncio
async def test_partly_refused_reply_counts_as_delivered(claw, monkeypatch):
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw

    def reply(messages, context, thread):
        Path(context.workspace, "out", "big.bin").write_bytes(b"x")
        tools.execute("send_file", {"path": "out/big.bin"})
        return "here it is"

    async def too_big(
        chat_id,
        path,
        caption = None,
    ):
        raise TelegramError("sendDocument", 413, "Request Entity Too Large")

    script.reply = reply
    monkeypatch.setattr(service.client, "upload_file", too_big)
    fake.inject_text("send it")
    out = await _sent(fake, 0, count = 2)
    texts = _texts(out)
    assert "here it is" in texts
    assert any(t.startswith("[claw] Telegram refused part of a reply: big.bin") for t in texts)
    assert await _wait_status(["done"]) == ["done"]


@pytest.mark.asyncio
async def test_blocked_bot_gets_each_answer_once_after_unblocking(claw, monkeypatch):
    """A blocked bot (403) is about the recipient: answers wait, in order, and go out once
    the owner unblocks it. Nothing is generated again and nothing is marked done unsent."""
    from core.claw.channels.telegram import TelegramError

    service, script, fake = claw
    monkeypatch.setattr(claw_service, "OUTBOX_RETRY_S", 1e9)  # only the test resends
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    real = service.client.send_html_chunk

    async def blocked(
        chat_id,
        chunk,
        *,
        reply_to = None,
    ):
        raise TelegramError("sendMessage", 403, "Forbidden: bot was blocked by the user")

    monkeypatch.setattr(service.client, "send_html_chunk", blocked)
    fake.inject_text("question A")
    assert await _wait_status(["answered"]) == ["answered"]
    fake.inject_text("question B")
    assert await _wait_status(["answered", "answered"]) == ["answered", "answered"]
    monkeypatch.setattr(service.client, "send_html_chunk", real)
    # Whichever send gets there first (this one, or B's own attempt), each goes out once.
    await service.flush_outbox()
    texts = [t for t in _texts(fake.sent) if t.startswith("answer to")]
    assert texts == ["answer to A", "answer to B"]
    assert len(script.calls) == 2
    assert await _wait_status(["done", "done"]) == ["done", "done"]


@pytest.mark.asyncio
async def test_retry_does_not_answer_an_older_failure_out_of_order(claw):
    """A's turn fails, B is answered, then /retry: B is not answered again, and A is reported
    as superseded instead of being marked done."""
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
    calls = len(script.calls)
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert "followed by newer ones" in out[0]["text"]
    await asyncio.sleep(0.5)
    assert len(script.calls) == calls
    with store.connect() as conn:
        rows = conn.execute("SELECT text, status FROM claw_inbound ORDER BY created_at").fetchall()
    assert [(r["text"], r["status"]) for r in rows] == [
        ("question A", "skipped"),
        ("question B", "done"),
    ]


@pytest.mark.asyncio
async def test_new_conversation_does_not_retry_old_failures(claw):
    service, script, fake = claw
    script.reply = lambda messages, context, thread: TurnFailed("failed", "template error")
    fake.inject_text("question")
    assert await _wait_status(["failed"]) == ["failed"]
    fake.inject_text("/new")
    seq = len(fake.sent)
    await _sent(
        fake, seq - 1, predicate = lambda o: any("fresh conversation" in t for t in _texts(o))
    )
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert "belong to an earlier conversation" in out[0]["text"]
    assert await _wait_status(["skipped"]) == ["skipped"]


@pytest.mark.asyncio
async def test_a_second_claw_on_the_same_home_is_refused(claw):
    """Start-up recovery requeues running work, so it must never run while another process
    still owns that work."""
    service, script, fake = claw
    job = store.create_job("r", "R", {"kind": "interval", "minutes": 60}, "UTC", "always", None)
    run = store.request_run(job["id"])
    store.start_run(run["id"], None)
    other = claw_service.ClawService(None)
    with pytest.raises(claw_service.ClawConflict):
        await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert store.last_run(job["id"])["status"] == "running"  # not requeued under the owner
    assert service.running and not other.running


@pytest.mark.asyncio
async def test_long_identical_finding_is_still_a_repeat(claw):
    from core.claw import jobs

    service, script, fake = claw
    jobs.manage(
        {
            "action": "add",
            "name": "papers",
            "schedule": "every 1h",
            "goal": "x",
            "deliver": "on_finding",
        },
        "UTC",
    )
    finding = (
        "New paper: " + "a faster attention kernel for long contexts. " * 160
    )  # about 6,400 characters

    def reply(messages, context, thread):
        tools.execute("job_done", {"notify": True, "message": finding})
        return "done"

    script.reply = reply
    _run_job(service, "papers")
    await _job_finished(service, "papers", 1)
    _run_job(service, "papers")
    finished = await _job_finished(service, "papers", 2)
    assert finished[-1]["outcome"] == "finding-repeat"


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
    assert not service.running and service.client is None and service._home_lock is None
    monkeypatch.setattr(claw_service.ClawService, "_prepare", real_prepare)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    assert service.running


@pytest.mark.asyncio
async def test_retry_after_new_skips_a_turn_of_the_old_conversation(claw):
    """/new while a turn runs, then that turn fails: its message belongs to the old
    conversation, so /retry in the new one skips it instead of answering nothing."""
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, context, thread: TurnFailed("failed", "template error")
    fake.inject_text("question")
    deadline = time.time() + 10
    while time.time() < deadline and not service._turn_active:
        await asyncio.sleep(0.05)
    fake.inject_text("/new")
    assert await _wait_status(["failed"]) == ["failed"]
    calls = len(script.calls)
    seq = len(fake.sent)
    fake.inject_text("/retry")
    out = await _sent(fake, seq)
    assert "belong to an earlier conversation" in out[0]["text"]
    await asyncio.sleep(0.5)
    assert len(script.calls) == calls
    assert not any("Nothing to answer" in t for t in _texts(fake.sent))
    assert await _wait_status(["skipped"]) == ["skipped"]


@pytest.mark.asyncio
async def test_a_cancelled_start_keeps_the_lock_until_preparation_ends(claw, monkeypatch):
    """Preparation runs in a worker thread that a cancel cannot stop, and it requeues work: no
    other claw may start on this home until that thread has finished."""
    import threading as _threading

    service, script, fake = claw
    await service.stop()
    entered, release = _threading.Event(), _threading.Event()
    real_prepare = claw_service.ClawService._prepare

    def slow(self):
        entered.set()
        release.wait(10)
        real_prepare(self)

    monkeypatch.setattr(claw_service.ClawService, "_prepare", slow)
    starting = asyncio.create_task(
        service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    )
    while not entered.is_set():
        await asyncio.sleep(0.01)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    other = claw_service.ClawService(None)
    with pytest.raises(claw_service.ClawConflict):  # the worker still runs
        await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    release.set()
    monkeypatch.setattr(claw_service.ClawService, "_prepare", real_prepare)
    deadline = time.time() + 10
    while True:  # free once the worker has finished
        try:
            await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
            break
        except claw_service.ClawConflict:
            assert time.time() < deadline
            await asyncio.sleep(0.05)
    assert other.running
    await other.stop()


def _thread_texts(thread_id: str) -> list[tuple[str, str]]:
    from storage import studio_db
    return [
        (m["role"], " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text"))
        for m in studio_db.list_chat_messages(thread_id)
    ]


@pytest.mark.asyncio
async def test_follow_up_sent_before_new_stays_in_its_conversation(claw):
    """A is being answered; the owner sends B, then /new, then C. B belongs to A's conversation
    and is answered there; C starts the new one on its own."""
    service, script, fake = claw
    script.delay = 1.0
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    old_thread = store.get_state(claw_service.THREAD_STATE_KEY)
    fake.inject_text("question A")
    deadline = time.time() + 10
    while time.time() < deadline and not service._turn_active:
        await asyncio.sleep(0.05)
    fake.inject_text("follow-up B")
    fake.inject_text("/new")
    fake.inject_text("question C")
    await _sent(fake, 0, timeout = 30, predicate = lambda o: "answer to C" in _texts(o))
    new_thread = store.get_state(claw_service.THREAD_STATE_KEY)
    assert new_thread != old_thread
    old = [text for role, text in _thread_texts(old_thread)]
    new = [text for role, text in _thread_texts(new_thread)]
    assert any("follow-up B" in t for t in old) and "answer to B" in old
    assert not any("follow-up B" in t for t in new)
    assert any("question C" in t for t in new) and "answer to C" in new
    c_call = script.calls[-1]["messages"]
    assert not any("follow-up B" in str(m.get("content")) for m in c_call)


@pytest.mark.asyncio
async def test_restart_answers_a_message_in_the_conversation_it_belongs_to(claw):
    """A runs, /new, B queued, restart: A is answered in its own conversation and B in the new
    one; neither is settled by the other's reply."""
    service, script, fake = claw
    script.delay = 30  # A is still running when the claw stops
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    fake.inject_text("question A")
    deadline = time.time() + 10
    while time.time() < deadline and not service._turn_active:
        await asyncio.sleep(0.05)
    fake.inject_text("/new")
    await _sent(fake, 0, predicate = lambda o: any("fresh conversation" in t for t in _texts(o)))
    fake.inject_text("question B")
    deadline = time.time() + 10
    while time.time() < deadline:
        with store.connect() as conn:
            if conn.execute("SELECT COUNT(*) FROM claw_inbound").fetchone()[0] == 2:
                break
        await asyncio.sleep(0.05)
    await service.stop()
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    out = await _sent(
        fake,
        0,
        timeout = 20,
        predicate = lambda o: "answer to A" in _texts(o) and "answer to B" in _texts(o),
    )
    texts = _texts(out)
    assert texts.index("answer to A") < texts.index("answer to B")
    assert await _wait_status(["done", "done"]) == ["done", "done"]


@pytest.mark.asyncio
async def test_messages_of_a_conversation_deleted_in_studio_are_skipped(claw):
    """A in progress and B queued, the claw stops, the owner deletes that conversation in
    Studio, the claw starts again: A and B are skipped with a notice, C is answered."""
    from storage import studio_db

    service, script, fake = claw
    script.delay = 30  # A is still running when the claw stops
    script.reply = lambda messages, context, thread: f"answer to {_last_user_text(messages)[-1:]}"
    thread = store.get_state(claw_service.THREAD_STATE_KEY)
    fake.inject_text("question A")
    deadline = time.time() + 10
    while time.time() < deadline and not service._turn_active:
        await asyncio.sleep(0.05)
    fake.inject_text("question B")
    deadline = time.time() + 10
    while time.time() < deadline:
        with store.connect() as conn:
            if conn.execute("SELECT COUNT(*) FROM claw_inbound").fetchone()[0] == 2:
                break
        await asyncio.sleep(0.05)
    await service.stop()
    studio_db.delete_chat_threads_with_active_runs([thread])
    script.delay = 0
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    await _sent(
        fake, 0, timeout = 20, predicate = lambda o: any("deleted in Studio" in t for t in _texts(o))
    )
    fake.inject_text("question C")
    await _sent(fake, 0, timeout = 20, predicate = lambda o: "answer to C" in _texts(o))
    assert await _wait_status(["skipped", "skipped", "done"]) == ["skipped", "skipped", "done"]


@pytest.mark.asyncio
async def test_a_failure_saving_the_message_does_not_leave_it_running(claw, monkeypatch):
    service, script, fake = claw

    def broken(self, inbound, thread_id):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(claw_service.ClawService, "_save_user_message", broken)
    fake.inject_text("question")
    assert await _wait_status(["failed"]) == ["failed"]


@pytest.mark.asyncio
async def test_a_start_cancelled_before_its_work_began_frees_the_lock_at_once(claw, monkeypatch):
    service, script, fake = claw
    await service.stop()
    queued_work = []  # what a busy worker pool holds: the work, not yet started
    blocked = asyncio.Event()
    real_to_thread = asyncio.to_thread
    prepared = []
    real_prepare = claw_service.ClawService._prepare

    def counting_prepare(self):
        prepared.append(1)
        real_prepare(self)

    async def busy_pool(func, *args, **kwargs):
        if getattr(func, "__name__", "") == "prepare":
            queued_work.append(func)
            blocked.set()
            await asyncio.Event().wait()
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(claw_service.ClawService, "_prepare", counting_prepare)
    monkeypatch.setattr(claw_service.asyncio, "to_thread", busy_pool)
    starting = asyncio.create_task(
        service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    )
    await blocked.wait()
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    monkeypatch.setattr(claw_service.asyncio, "to_thread", real_to_thread)
    other = claw_service.ClawService(None)
    await other.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")  # no wait
    assert other.running
    await other.stop()
    queued_work[0]()  # the pool gets to it at last: an abandoned start does no work
    assert len(prepared) == 1  # only the second start prepared


@pytest.mark.asyncio
async def test_a_failure_after_saving_the_message_does_not_duplicate_it(claw, monkeypatch):
    """The Studio save succeeds, linking it to the queue fails, /retry: one Studio message."""
    from storage import studio_db

    service, script, fake = claw
    script.reply = lambda messages, context, thread: "the answer"
    real_link = store.set_inbound_message
    failures = [RuntimeError("database is locked")]

    def flaky_link(inbound_id, message_id):
        if failures:
            raise failures.pop()
        real_link(inbound_id, message_id)

    monkeypatch.setattr(store, "set_inbound_message", flaky_link)
    fake.inject_text("make a plot")
    assert await _wait_status(["failed"]) == ["failed"]
    seq = len(fake.sent)
    fake.inject_text("/retry")
    await _sent(fake, seq, timeout = 20, predicate = lambda o: "the answer" in _texts(o))
    thread = store.get_state(claw_service.THREAD_STATE_KEY)
    users = [m for m in studio_db.list_chat_messages(thread) if m["role"] == "user"]
    assert len(users) == 1
    assert sum("make a plot" in str(m.get("content")) for m in script.calls[-1]["messages"]) == 1


@pytest.mark.asyncio
async def test_a_setup_failure_in_a_turn_or_a_job_settles_it(claw, monkeypatch):
    """A failure while preparing a turn or a job run, after it was marked running, settles it:
    the chat message can be retried and the job run is finished as failed."""
    from core.claw import jobs

    service, script, fake = claw
    script.reply = lambda messages, context, thread: "ok"
    real_context = claw_service.ClawService._context
    failures = [RuntimeError("database is locked")]

    def flaky_context(
        self,
        kind,
        slug = None,
    ):
        if failures:
            raise failures.pop()
        return real_context(self, kind, slug)

    monkeypatch.setattr(claw_service.ClawService, "_context", flaky_context)
    fake.inject_text("question")
    assert await _wait_status(["failed"]) == ["failed"]
    assert service._turn_active is False
    jobs.manage(
        {"action": "add", "name": "q", "schedule": "daily 09:00", "goal": "x", "deliver": "always"},
        "UTC",
    )
    failures.append(RuntimeError("database is locked"))
    jobs.manage({"action": "run", "name": "q"}, "UTC")
    service._jobs_wake.set()
    finished = await _job_finished(service, "q", 1)
    assert finished[-1]["status"] == "failed"
    job_id = store.get_job("q")["id"]
    assert store.last_run(job_id)["status"] == "failed"
    assert store.request_run(job_id) is not None  # not blocked by a stuck run
