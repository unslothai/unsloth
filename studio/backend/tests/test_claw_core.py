# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw core: store, jobs, tools, prompt, memory and heartbeat files (no model, no Telegram)."""

from __future__ import annotations

import os
import stat
import uuid
from pathlib import Path

import pytest

from core.claw import config as claw_config
from core.claw import history, jobs, prompt, store, tools, workspace


@pytest.fixture(autouse = True)
def ws(tmp_path, monkeypatch):
    directory = tmp_path / "workspace"
    (directory / "out").mkdir(parents = True)
    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(directory))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    return directory


def _context(
    ws: Path,
    kind: str = "chat",
    full_access: bool = False,
    slug = None,
):
    return tools.ClawContext(
        kind = kind,
        workspace = str(ws),
        full_access = full_access,
        timezone = "Europe/Berlin",
        job_slug = slug,
    )


def test_config_roundtrip_and_private_modes():
    config = claw_config.load_config()
    assert config["access"] == "sandbox"
    config["telegram"]["owner_user_id"] = 5
    config["telegram"]["owner_chat_id"] = 5
    path = claw_config.save_config(config)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert claw_config.is_paired(claw_config.load_config())
    secret = claw_config.save_token("123:abc")
    assert stat.S_IMODE(os.stat(secret).st_mode) == 0o600
    assert claw_config.load_token() == "123:abc"
    assert claw_config.redact("url bot123:abc/getMe", "123:abc") == "url bot<token>/getMe"


def _tg(
    key,
    bot,
    chat,
    text,
    sent_at,
    thread = None,
):
    return store.add_inbound(
        "telegram",
        key,
        text,
        [],
        sent_at = sent_at,
        thread_id = thread,
        bot_id = bot,
        chat_id = chat,
    )


def test_inbound_dedupes_redelivered_updates():
    first = _tg("tg:7:10", 7, 1, "hi", 1000)
    assert first is not None
    assert _tg("tg:7:10", 7, 1, "hi", 1000) is None
    assert [row["text"] for row in store.queued_inbound((7, 1))] == ["hi"]
    store.mark_inbound([first["id"]], "running")
    assert store.queued_inbound((7, 1)) == []
    assert store.requeue_running() == 1
    assert len(store.queued_inbound((7, 1))) == 1


def test_inbound_is_scoped_to_the_pairing():
    mine = _tg("tg:7:1", 7, 1, "mine", 1000, "t")
    other_chat = _tg("tg:7:2", 7, 2, "other chat", 1001, "t")
    other_bot = _tg("tg:8:1", 8, 1, "other bot", 1002, "t")
    assert [row["text"] for row in store.queued_inbound((7, 1))] == ["mine"]
    for row in (mine, other_chat, other_bot):
        store.mark_inbound([row["id"]], "failed")
    assert store.requeue_failed("t", (7, 2)) == 1
    assert [row["text"] for row in store.queued_inbound((7, 2))] == ["other chat"]
    assert store.queued_inbound((7, 1)) == [] and store.queued_inbound((8, 1)) == []


def test_window_messages_are_answered_whatever_the_pairing():
    window = store.add_inbound("studio", "studio:a", "from the window", [], sent_at = 5)
    telegram = _tg("tg:7:1", 7, 1, "from the phone", 6)
    assert [row["id"] for row in store.queued_inbound(None)] == [window["id"]]
    assert [row["id"] for row in store.queued_inbound((7, 1))] == [window["id"], telegram["id"]]
    assert store.remove_queued(window["id"]) == "removed"
    assert [row["id"] for row in store.queued_inbound((7, 1))] == [telegram["id"]]
    assert store.remove_queued(telegram["id"]) == "removed"
    assert store.queued_inbound((7, 1)) == []
    assert store.inbound_by_key("tg:7:1")["status"] == "removed"
    assert store.remove_queued(telegram["id"]) == "unknown"
    taken = _tg("tg:7:3", 7, 3, "taken", 7)
    store.mark_inbound([taken["id"]], "running")
    assert store.remove_queued(taken["id"]) == "started"
    assert store.remove_queued("nope") == "unknown"


def test_job_tool_add_update_pause_resume_delete():
    tz = "Europe/Berlin"
    created = jobs.manage(
        {
            "action": "create",
            "title": "Morning News",
            "when": "daily 09:00",
            "prompt": "Send the news.",
        },
        tz,
    )
    assert "morning-news" in created and "created" in created and "on_finding" in created
    job = store.get_job("morning-news")
    assert job["schedule"] == {"kind": "daily", "time": "09:00"}
    assert job["nextRunAt"] and job["nextRunAt"] > store.now_ms()
    goal, focus = workspace.read_job_goal("morning-news")
    assert goal == "Send the news." and focus == ""
    assert "Error" in jobs.manage(
        {"action": "add", "name": "morning news", "schedule": "daily 10:00", "goal": "x"}, tz
    )
    updated = jobs.manage(
        {"action": "update", "name": "morning-news", "focus": "AI news only", "notify": "always"},
        tz,
    )
    assert "updated" in updated and "Focus changed" in updated
    assert workspace.read_job_goal("morning-news") == ("Send the news.", "AI news only")
    assert store.get_job("morning-news")["deliver"] == "always"
    assert "paused" in jobs.manage({"action": "disable", "name": "morning-news"}, tz)
    assert not store.get_job("morning-news")["enabled"]
    assert "resumed" in jobs.manage({"action": "enable", "name": "morning-news"}, tz)
    assert "will run now" in jobs.manage({"action": "run_now", "name": "morning-news"}, tz)
    assert [run["source"] for run in store.queued_runs()] == ["manual"]
    listing = jobs.manage({"action": "list"}, tz)
    assert "- **morning-news** · daily 09:00" in listing
    assert "deleted" in jobs.manage({"action": "remove", "name": "morning-news"}, tz)
    assert store.get_job("morning-news") is None
    assert jobs.manage({"action": "list"}, tz) == "No jobs yet."


def _entry(text = "x"):
    return {
        "channel": "telegram",
        "bot_id": 7,
        "chat_id": 1,
        "source": "test",
        "steps": [{"html": text}],
    }


def test_claiming_a_due_job_queues_its_run_with_the_schedule_advance():
    job = store.create_job(
        "a", "A", {"kind": "interval", "minutes": 30}, "UTC", "always", store.now_ms() - 1
    )
    assert store.claim_due_runs(store.now_ms(), lambda j: store.now_ms() + 1_800_000) == 1
    (run,) = store.queued_runs()
    assert run["jobId"] == job["id"] and run["source"] == "schedule"
    assert store.get_job("a")["nextRunAt"] > store.now_ms()
    store.update_job(job["id"], nextRunAt = store.now_ms() - 1)
    assert store.claim_due_runs(store.now_ms(), lambda j: None) == 0
    store.start_run(run["id"], None)
    assert store.claim_due_runs(store.now_ms(), lambda j: None) == 0
    store.finish_run(run["id"], "succeeded", outcome = "nothing")
    assert store.claim_due_runs(store.now_ms(), lambda j: None) == 1
    assert store.get_job("a")["nextRunAt"] is None


def test_answer_and_delivery_are_recorded_together():
    row = _tg("tg:7:1", 7, 1, "hi", 1000, "t")
    store.mark_inbound([row["id"]], "running")
    store.record_answer([row["id"]], [_entry("hello")])
    (pending,) = store.pending_outbox()
    assert pending["steps"] == [{"html": "hello"}] and pending["sent"] == 0
    assert store.requeue_running() == 0
    store.outbox_progress(pending["id"], pending["steps"], 1)
    assert store.pending_outbox()[0]["sent"] == 1
    store.outbox_done(pending["id"])
    assert store.outbox_count() == 0


def test_reports_queued_at_once_are_all_kept(monkeypatch):
    import threading
    import time

    from core.claw import conversation

    real_get = store.get_state

    def slow_get(key, default = None):
        value = real_get(key, default)
        if key == conversation.DELIVERIES_KEY:
            time.sleep(0.05)
        return value

    monkeypatch.setattr(store, "get_state", slow_get)
    store.set_state(conversation.DELIVERIES_KEY, [{"id": "a"}])
    callers = [
        threading.Thread(target = conversation.Conversation.queue_deliveries, args = ([{"id": "b"}],)),
        threading.Thread(target = conversation.Conversation.queue_deliveries, args = ([{"id": "c"}],)),
        threading.Thread(target = conversation._drop_written, args = (["a"],)),
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    kept = {item["id"] for item in real_get(conversation.DELIVERIES_KEY)}
    assert kept == {"b", "c"}


def test_repeat_check_compares_with_the_last_message_queued_for_the_owner():
    job = store.create_job("j", "J", {"kind": "interval", "minutes": 30}, "UTC", "always", None)
    finding = "New paper on a faster attention kernel. " * 200
    first = store.request_run(job["id"])
    store.finish_run(first["id"], "succeeded", message = finding, deliver = (_entry(),))
    assert store.last_delivered_message(job["id"]) == finding
    second = store.request_run(job["id"])
    store.finish_run(second["id"], "succeeded", outcome = "nothing", message = "quiet")
    assert store.last_delivered_message(job["id"]) == finding
    assert store.recent_runs(job["id"], 1)[0]["delivered"] is False


def test_claw_tools_offered_only_inside_a_claw_request(ws):
    assert tools.offered() is None
    assert tools.execute("job", {"action": "list"}) is None
    token = tools.activate(_context(ws))
    try:
        names = [t["function"]["name"] for t in tools.offered()]
        assert names == [
            "send_file",
            "job",
            "heartbeat",
            "claw_status",
            "search_past_conversations",
            "studio",
            "start_research",
        ]
        assert "not available" in tools.execute("job_done", {"notify": True, "message": "x"})
    finally:
        tools.deactivate(token)
    token = tools.activate(_context(ws, kind = "job", slug = "s"))
    try:
        assert [t["function"]["name"] for t in tools.offered()] == [
            "send_file",
            "job_done",
            "studio",
        ]
        assert "not available" in tools.execute("job", {"action": "list"})
    finally:
        tools.deactivate(token)


def _png(path: Path, colours: bool) -> None:
    from PIL import Image

    image = Image.new("RGB", (64, 64), (255, 0, 0))
    if colours:
        for x in range(64):
            image.putpixel((x, x), (0, 0, 255))
    image.save(path)


def test_send_file_containment_and_flat_image_guard(ws, tmp_path):
    context = _context(ws)
    token = tools.activate(context)
    try:
        _png(ws / "out" / "good.png", colours = True)
        result = tools.execute("send_file", {"path": "out/good.png", "caption": "a plot"})
        assert result.startswith("Queued out/good.png (photo")
        [queued] = context.files
        assert queued["caption"] == "a plot" and queued["source"] == "out/good.png"
        staged = Path(queued["path"])
        assert ws.resolve() not in staged.resolve().parents
        assert staged.read_bytes() == (ws / "out" / "good.png").read_bytes()
        assert "Already queued" in tools.execute("send_file", {"file": "out/good.png"})
        _png(ws / "out" / "red.png", colours = False)
        refused = tools.execute("send_file", {"path": "out/red.png"})
        assert refused.startswith("Not sent") and "#ff0000" in refused
        assert tools.execute("send_file", {"path": "out/red.png"}).startswith("Queued")
        outside = tmp_path / "secret.txt"
        outside.write_text("x")
        blocked = tools.execute("send_file", {"path": str(outside)})
        assert "outside the workspace" in blocked and "cp" in blocked
        escape = tools.execute("send_file", {"path": "../secret.txt"})
        assert "outside the workspace" in escape
        missing = tools.execute("send_file", {"path": "out/nope.png"})
        assert "does not exist" in missing and "out/good.png" in missing
        (ws / "link.txt").symlink_to(outside)
        assert "outside the workspace" in tools.execute("send_file", {"path": "link.txt"})
    finally:
        tools.deactivate(token)


def test_send_file_full_access_sends_outside_files(ws, tmp_path):
    context = _context(ws, full_access = True)
    token = tools.activate(context)
    try:
        outside = tmp_path / "report.pdf"
        outside.write_bytes(b"%PDF-1.4 test")
        assert tools.execute("send_file", {"path": str(outside)}).startswith("Queued")
        assert Path(context.files[0]["path"]).read_bytes() == b"%PDF-1.4 test"
    finally:
        tools.deactivate(token)


def test_a_link_in_place_of_a_file_is_never_followed(ws):
    workspace.seed_templates()
    secret = ws.parent / "secret.txt"
    secret.write_text("TOKEN-123")
    (ws / "SOUL.md").unlink()
    (ws / "SOUL.md").symlink_to(secret)
    assert "TOKEN-123" not in prompt.system_prompt("chat", "sandbox", "UTC", str(ws))
    (ws / workspace.HEARTBEAT_FILE).unlink()
    (ws / workspace.HEARTBEAT_FILE).symlink_to(ws.parent / "elsewhere.md")
    workspace.heartbeat_add("Check the cluster")
    assert not (ws.parent / "elsewhere.md").exists()
    assert "cluster" in (ws / workspace.HEARTBEAT_FILE).read_text()


def test_job_done_writes_state_once(ws):
    context = _context(ws, kind = "job", slug = "price-watch")
    token = tools.activate(context)
    try:
        assert "message is required" in tools.execute("job_done", {"notify": True})
        ok = tools.execute(
            "job_done", {"notify": "false", "message": "", "state": "Checked up to 1e9."}
        )
        assert ok.startswith("Recorded")
        assert context.job_done == {"notify": False, "message": "", "state": "Checked up to 1e9."}
        assert workspace.read_job_state("price-watch") == "Checked up to 1e9."
        assert "already called" in tools.execute("job_done", {"notify": True, "message": "x"})
    finally:
        tools.deactivate(token)
    workspace.write_job_state("price-watch", "second")
    assert (
        workspace.job_dir("price-watch") / "STATE.prev.md"
    ).read_text().strip() == "Checked up to 1e9."


def _thread(rows: list[tuple]) -> str:
    from storage import studio_db

    thread = str(uuid.uuid4())
    studio_db.upsert_chat_thread(
        {
            "id": thread,
            "title": "t",
            "modelType": "base",
            "modelId": "m",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    messages = [
        {
            "id": i,
            "threadId": thread,
            "parentId": rows[n - 1][0] if n else None,
            "role": r,
            "content": c,
            "metadata": m,
            "createdAt": 10 * (n + 1),
        }
        for n, (i, r, c, m) in enumerate(rows)
    ]
    studio_db.sync_chat_messages(thread, messages, return_rows = False)
    return thread


def test_history_messages_text_only_and_merged():
    call = {
        "type": "tool-call",
        "toolCallId": "c",
        "toolName": "python",
        "args": {},
        "argsText": "{}",
    }
    thread = _thread(
        [
            (
                "u1",
                "user",
                [{"type": "text", "text": "hello"}],
                {"claw": {"prefix": "[P1]", "modelText": "hello"}},
            ),
            (
                "u2",
                "user",
                [{"type": "text", "text": "again"}],
                {"claw": {"prefix": "[P2]", "modelText": "again"}},
            ),
            ("a1", "assistant", [call, {"type": "text", "text": "done"}], {}),
        ]
    )
    history = prompt.history_messages(thread)
    assert history == [
        {"role": "user", "content": "[P1]\nhello\n\n[P2]\nagain"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {"name": "python", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c", "name": "python", "content": "(no output)"},
        {"role": "assistant", "content": "done"},
    ]
    assert prompt.has_tool_history(history)
    assert prompt.history_messages(thread, with_tools = False)[-1] == {
        "role": "assistant",
        "content": "done",
    }


def test_a_compacted_reply_keeps_the_epoch_studio_started():
    import asyncio
    import json

    from core.inference.llama_cpp import _sticky_compaction_details
    from core.scheduled_tasks.scheduler import Answer, _ToolSteps, answer_parts

    fit = {"fits": True, "checkpoint": True, "boundary_messages": 4}
    lines = [
        "data: "
        + json.dumps({"choices": [], "context_truncated": {**fit, "checkpoint_started": True}}),
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "answer 2"}}]}),
        "data: "
        + json.dumps({"choices": [], "context_truncated": {**fit, "checkpoint_started": False}}),
        "data: [DONE]",
    ]

    async def relay(steps):
        async def stream():
            for line in lines:
                yield line

        return [line async for line in steps.relay(stream())]

    steps = _ToolSteps()
    assert asyncio.run(relay(steps)) == lines
    answer = Answer(content = steps.text, reasoning = "", model = "m", replay = steps.replay)
    parts, metadata = answer_parts(answer, {"claw": {}}, "m", "m", 1, 2)
    assert metadata["contextTruncation"]["checkpoint_started"] is True

    texts = [
        (role, f"{'question' if role == 'user' else 'answer'} {n}")
        for n in range(3)
        for role in ("user", "assistant")
    ]
    rows = [
        (f"m{n}", role, [{"type": "text", "text": text}], {})
        for n, (role, text) in enumerate(texts)
    ]
    thread = _thread([*rows[:-1], ("m5", "assistant", parts, metadata)])
    wire = [{"role": role, "content": text} for role, text in [*texts, ("user", "question 3")]]
    assert _sticky_compaction_details(thread, wire, context_policy = "checkpoint")[:2] == (4, True)


def test_replayed_tool_calls_are_verbatim_and_valid_json():
    long_code = "print('x')\n" * 400
    parts = [
        {
            "type": "tool-call",
            "toolName": "python",
            "args": {"code": long_code},
            "argsText": "{bad json",
            "result": "y" * 5000,
        },
        {
            "type": "tool-call",
            "toolName": "terminal",
            "argsText": '{"command": "ls"}',
            "result": {"text": "a b", "images": []},
        },
        {"type": "tool-call", "toolName": "x", "argsText": "not json at all"},
        {"type": "text", "text": "final"},
    ]
    replay = prompt._assistant_messages(parts, [0])
    calls = replay[0]["tool_calls"]
    import json as _json

    assert _json.loads(calls[0]["function"]["arguments"]) == {"code": long_code}
    assert calls[1]["function"]["arguments"] == '{"command": "ls"}'
    assert _json.loads(calls[2]["function"]["arguments"]) == {}
    assert [m["role"] for m in replay] == ["assistant", "tool", "tool", "tool", "assistant"]
    assert replay[1]["content"] == "y" * 5000 and replay[2]["content"] == "a b"
    assert replay[3]["content"] == "(no output)"


def test_send_file_sends_what_was_checked_even_if_swapped_afterwards(ws, tmp_path):
    context = _context(ws)
    token = tools.activate(context)
    try:
        (ws / "out" / "report.txt").write_text("the real report")
        assert tools.execute("send_file", {"path": "out/report.txt"}).startswith("Queued")
        secret = tmp_path / "secret.txt"
        secret.write_text("TOKEN")
        (ws / "out" / "report.txt").unlink()
        (ws / "out" / "report.txt").symlink_to(secret)
        assert Path(context.files[0]["path"]).read_text() == "the real report"
    finally:
        tools.deactivate(token)


def test_a_queued_file_outlives_studios_staging_cache_until_it_is_sent(ws):
    from core.claw import delivery
    from utils.paths.path_utils import _prune_open_staging
    from utils.paths.storage_roots import cache_root

    context = _context(ws)
    token = tools.activate(context)
    try:
        for name in ("waiting.txt", "sent.txt"):
            (ws / "out" / name).write_text(name)
            assert tools.execute("send_file", {"path": f"out/{name}"}).startswith("Queued")
    finally:
        tools.deactivate(token)
    waiting, sent = (Path(item["path"]) for item in context.files)
    store.queue_outbox(
        {
            "channel": "telegram",
            "bot_id": 7,
            "chat_id": 1,
            "source": "reply",
            "steps": [{"file": str(waiting), "caption": ""}],
        }
    )
    long_ago = os.path.getmtime(waiting) - 31 * 24 * 3600
    for folder in [*(cache_root() / "open-staging").iterdir(), waiting.parent, sent.parent]:
        os.utime(folder, (long_ago, long_ago))
    _prune_open_staging(cache_root() / "open-staging")
    delivery.prune_sent_files()
    assert waiting.read_text() == "waiting.txt" and not sent.exists()


def test_private_writes_work_without_fchmod(monkeypatch):
    monkeypatch.delattr(os, "fchmod", raising = False)
    path = claw_config.save_token("123:abc")
    assert claw_config.load_token() == "123:abc"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def _pdf_bytes(text: str) -> bytes:
    import fitz

    document = fitz.open()
    document.new_page().insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def test_uploads_never_replace_workspace_files(ws, monkeypatch):
    from core.claw import files as claw_files

    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(ws))
    (ws / "inbox" / "d").mkdir(parents = True)
    (ws / "inbox" / "d" / "report.pdf.txt").write_text("the owner's notes")
    (ws / "inbox" / "d" / "report.pdf").write_text("an older upload")
    saved = workspace.write_new_file("inbox/d/report.pdf", _pdf_bytes("quarterly numbers"))
    assert saved == "inbox/d/report-1.pdf"
    info = claw_files.describe_file(saved, (ws / saved).read_bytes(), "application/pdf")
    assert (ws / "inbox" / "d" / "report.pdf.txt").read_text() == "the owner's notes"
    assert (ws / "inbox" / "d" / "report.pdf").read_text() == "an older upload"
    text_path = info["note"].split("Its text is in ")[1].split(".txt")[0] + ".txt"
    assert text_path == "inbox/d/report-1.pdf.txt"
    assert "quarterly numbers" in (ws / text_path).read_text()


def test_backend_workspace_writes_and_reads_do_not_follow_links(ws, tmp_path, monkeypatch):
    from core.claw import files as claw_files

    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(ws))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.png").write_bytes(b"\x89PNG private")
    (ws / "inbox").symlink_to(outside, target_is_directory = True)
    with pytest.raises(OSError):
        workspace.write_new_file("inbox/d/a.txt", b"x")
    assert sorted(p.name for p in outside.iterdir()) == ["secret.png"]
    (ws / "pics").mkdir()
    (ws / "pics" / "a.txt").symlink_to(outside / "secret.png")
    assert workspace.write_new_file("pics/a.txt", b"new") == "pics/a-1.txt"
    assert (outside / "secret.png").read_bytes() == b"\x89PNG private"
    (ws / "pics" / "photo.png").symlink_to(outside / "secret.png")
    with pytest.raises(OSError):
        workspace.read_file("pics/photo.png", 1 << 20)
    parts = claw_files.with_images(
        "look", [{"path": "pics/photo.png", "mime": "image/png"}], str(ws)
    )
    assert parts == [{"type": "text", "text": "look"}]


def test_workspace_read_checks_the_opened_file_without_nofollow(ws, tmp_path, monkeypatch):
    from core.inference import file_history

    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(ws))
    monkeypatch.setattr(file_history, "DIR_FD_WALK", False)
    monkeypatch.delattr(os, "O_NOFOLLOW")
    (tmp_path / "private.png").write_bytes(b"private")
    (ws / "pics").mkdir()
    (ws / "pics" / "photo.png").symlink_to(tmp_path / "private.png")
    (ws / "pics" / "mine.png").write_bytes(b"mine")
    with pytest.raises(OSError):
        workspace.read_file("pics/photo.png", 1 << 20)
    assert workspace.read_file("pics/mine.png", 1 << 20) == b"mine"


def test_provider_replay_data_goes_back_with_its_tool_round():
    signature = {"google": {"thought_signature": "sig-1"}}
    items = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}]
    parts = [
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "terminal",
            "args": {"command": "ls"},
            "result": "a.txt",
            "extra_content": signature,
        },
        {"type": "text", "text": "One file."},
    ]
    metadata = {"openaiResponsesReasoning": {"byToolCall": {"c1": items}}}
    first = prompt._assistant_messages(parts, [0], metadata)[0]
    assert first["tool_calls"][0]["extra_content"] == signature
    assert first["extra_content"] == {"openai_responses_reasoning": items}
    assert "extra_content" not in prompt._assistant_messages(parts, [0])[0]


def test_tool_rounds_stay_apart_when_nothing_separates_them():
    def call(call_id, round_id):
        return {
            "type": "tool-call",
            "toolCallId": call_id,
            "toolName": "terminal",
            "args": {},
            "result": "ok",
            "provenance": {"source": "local", "round_id": round_id},
        }

    metadata = {"openaiResponsesReasoning": {"byToolCall": {"a": ["ra"], "c": ["rc"]}}}
    parts = [call("a", 0), call("b", 0), call("c", 1), {"type": "text", "text": "Done."}]
    replay = prompt._assistant_messages(parts, [0], metadata)
    rounds = [m for m in replay if m.get("tool_calls")]
    assert [[c["id"] for c in m["tool_calls"]] for m in rounds] == [["a", "b"], ["c"]]
    assert [m["extra_content"]["openai_responses_reasoning"] for m in rounds] == [["ra"], ["rc"]]
    assert [m["role"] for m in replay] == [
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]


def test_saving_settings_keeps_the_stored_endpoint(monkeypatch):
    from core.claw import service

    config = claw_config.load_config()
    config["telegram"]["api_base"] = "https://stored.example"
    claw_config.save_config(config)
    monkeypatch.setenv(claw_config.API_BASE_ENV, "http://127.0.0.1:9")
    assert claw_config.load_config()["telegram"]["api_base"] == "http://127.0.0.1:9"
    claw = service.ClawService(None)
    claw.config = {"heartbeat": {"enabled": True, "every_minutes": 30}}
    claw.persist_config()
    monkeypatch.delenv(claw_config.API_BASE_ENV)
    saved = claw_config.load_config()
    assert (
        saved["telegram"]["api_base"] == "https://stored.example" and saved["heartbeat"]["enabled"]
    )


def test_a_long_memory_file_keeps_its_newest_lines_and_says_what_is_hidden(ws):
    lines = [f"- fact {i} " + "x" * 40 for i in range(400)]
    (ws / "MEMORY.md").write_text("# Memory\n" + "\n".join(lines) + "\n")
    shown = dict(workspace.persona_sections(True))["MEMORY.md"]
    assert "- fact 0 " in shown and "- fact 399 " in shown and "- fact 200 " not in shown
    assert "its middle is not shown" in shown and "edit_file" in shown
    assert len(shown.encode()) < workspace.MEMORY_CAP + 300


def test_a_nearly_full_memory_file_shows_its_size(ws):
    (ws / "MEMORY.md").write_text("x" * 7500)
    (heading,) = [name for name, _ in workspace.persona_sections(True) if "MEMORY" in name]
    assert heading.startswith("MEMORY.md (7.3 KB of 8 KB used")


def test_persona_files_shrink_to_a_small_window(ws):
    for name, cap in [*workspace.PERSONA_FILES, ("MEMORY.md", workspace.MEMORY_CAP)]:
        (ws / name).write_text(f"{name}\n" + "word " * (cap // 5))
    (ws / "USER.md").write_text("- Name: Ada")
    whole = sum(len(text) for _, text in workspace.persona_sections(True))
    small = dict(workspace.persona_sections(True, 8192))
    assert sum(len(text) for text in small.values()) < 8192 + 6 * 250 < whole
    assert small["USER.md"] == "- Name: Ada"
    assert sum(len(t) for _, t in workspace.persona_sections(True, 131072)) == whole


def test_an_edit_that_overfills_memory_tells_the_model(ws):
    from core.inference.tools import _edit_file  # noqa: F401  the receipt this extends

    (ws / "MEMORY.md").write_text("y" * 9000)
    (ws / "notes.md").write_text("y" * 9000)
    token = tools.activate(_context(ws))
    try:
        told = tools.after_edit({"path": "MEMORY.md"}, "Edited ./MEMORY.md (1 replacement)")
        assert "over the 8 KB you are shown" in told
        assert tools.after_edit({"path": "notes.md"}, "Edited ./notes.md") == "Edited ./notes.md"
        assert tools.after_edit({"path": "MEMORY.md"}, "Error: no match") == "Error: no match"
    finally:
        tools.deactivate(token)
    assert tools.after_edit({"path": "MEMORY.md"}, "Edited ./MEMORY.md") == "Edited ./MEMORY.md"


def test_changing_the_focus_keeps_a_long_goal_whole():
    goal = "\n".join(f"step {i}" for i in range(2000))
    workspace.write_job_goal("long", goal)
    workspace.set_job_focus("long", "now this")
    assert workspace.read_job_goal("long") == (goal, "now this")


def test_a_goal_too_long_to_be_shown_is_refused():
    text = jobs.manage(
        {"action": "add", "name": "big", "schedule": "every 1h", "goal": "x" * 9000}, "UTC"
    )
    assert text.startswith("Error: goal is too long") and store.get_job("big") is None


def test_done_heartbeat_tasks_do_not_pile_up(ws):
    for i in range(workspace.HEARTBEAT_DONE_KEEP + 5):
        workspace.heartbeat_add(f"task number {i} of many")
        workspace.heartbeat_done(f"task number {i} of many")
    text = (ws / "HEARTBEAT.md").read_text()
    assert text.count("- [x]") == workspace.HEARTBEAT_DONE_KEEP
    assert "task number 4 of" not in text and "task number 24 of" in text
    assert "## Active" in text and workspace.heartbeat_tasks() == []


@pytest.mark.parametrize(
    ("clock", "start", "end", "until"),
    [
        ("23:30", "22:00", "07:00", "07:00"),
        ("06:59", "22:00", "07:00", "07:00"),
        ("07:00", "22:00", "07:00", None),
        ("13:00", "12:00", "14:30", "14:30"),
        ("12:00", "22:00", "07:00", None),
        ("23:30", "22:00", None, None),
        ("23:30", "22:00", "22:00", None),
    ],
)
def test_quiet_hours(clock, start, end, until):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    hour, minute = map(int, clock.split(":"))
    at = datetime(2026, 12, 21, hour, minute, tzinfo = ZoneInfo("Europe/Berlin"))
    ms = int(at.timestamp() * 1000)
    ends = jobs.quiet_until({"quiet_start": start, "quiet_end": end}, "Europe/Berlin", ms)
    if until is None:
        assert ends is None
    else:
        assert 0 < ends - ms < 24 * jobs.HOUR_MS
        assert store.local_time(ends, "Europe/Berlin").strftime("%H:%M") == until


def test_finished_one_time_jobs_are_done_then_removed():
    jobs.manage({"action": "add", "name": "ping", "schedule": "in 20m", "goal": "g"}, "UTC")
    job = store.get_job("ping")
    store.update_job(job["id"], nextRunAt = None)
    store.request_run(job["id"])
    (run,) = store.queued_runs()
    store.finish_run(run["id"], "succeeded", outcome = "nothing")
    assert "1 done" in jobs.list_text() and "next" not in jobs.list_text()
    assert "new schedule" in jobs.manage({"action": "resume", "name": "ping"}, "UTC")
    assert jobs.prune_finished() == 0
    with store.connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET finished_at = finished_at - ?", (jobs.FINISHED_KEEP_MS + 1,)
        )
    assert jobs.prune_finished() == 1 and store.get_job("ping") is None


def test_tables_from_before_retries_get_the_new_columns():
    from storage import studio_db

    with studio_db.connection() as conn:
        for statement in store._SCHEMA:
            conn.execute(statement)
    store._schema_ready.clear()
    jobs.manage({"action": "add", "name": "old", "schedule": "every 1h", "goal": "g"}, "UTC")
    store.request_run(store.get_job("old")["id"])
    (run,) = store.queued_runs()
    assert run["attempt"] == 0 and run["retryAt"] is None and run["restarts"] == 0


def test_heartbeat_tasks_are_marked_done_by_text_not_position():
    for task in ("Check the render", "Watch the GPU price", "Tell me when the upload ends"):
        workspace.heartbeat_add(task)
    assert workspace.heartbeat_done("2").startswith("Error: name the task by its text")
    workspace.heartbeat_done("render")
    workspace.heartbeat_done("GPU price")
    assert workspace.heartbeat_tasks() == ["Tell me when the upload ends"]


DAY_MS = 24 * 3600 * 1000
NOV_3 = 1793750400000


@pytest.fixture()
def project():
    from storage import studio_db

    project_id = str(uuid.uuid4())
    studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "Claw",
            "instructions": "",
            "mcpServerIds": None,
            "archived": False,
            "system": "claw",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    store.set_state(workspace.PROJECT_STATE_KEY, project_id)
    return project_id


def _conversation(
    project_id: str,
    rows: list[tuple],
    created: int,
    archived: bool = False,
) -> str:
    from storage import studio_db

    thread = str(uuid.uuid4())
    studio_db.upsert_chat_thread(
        {
            "id": thread,
            "title": "Claw",
            "modelType": "base",
            "modelId": "m",
            "createdAt": created,
            "updatedAt": created,
            "projectId": project_id,
            "archived": archived,
        }
    )
    ids = [str(uuid.uuid4()) for _ in rows]
    studio_db.sync_chat_messages(
        thread,
        [
            {
                "id": ids[n],
                "threadId": thread,
                "parentId": ids[n - 1] if n else None,
                "role": role,
                "content": [{"type": "text", "text": content}]
                if isinstance(content, str)
                else content,
                "metadata": meta,
                "createdAt": created + 60_000 * n,
            }
            for n, (role, content, meta) in enumerate(rows)
        ],
        return_rows = False,
    )
    return thread


def _past(
    ws: Path,
    args: dict,
    current = None,
    kind: str = "chat",
) -> str:
    context = _context(ws, kind = kind)
    context.thread_id = current
    token = tools.activate(context)
    try:
        return tools.execute("search_past_conversations", args)
    finally:
        tools.deactivate(token)


def test_past_conversations_find_an_old_decision(ws, project):
    old = _conversation(
        project,
        [
            ("user", "I signed up for the half marathon. What target pace is realistic?", None),
            (
                "assistant",
                "With a 52:00 10k, about 5:10 per km is a solid half marathon target.",
                None,
            ),
            ("user", "Let's go with 5:35 per km then, a finish around 1:58.", None),
            ("assistant", "5:35 it is.", None),
        ],
        NOV_3,
    )
    for n in range(12):
        _conversation(project, [("user", f"Pasta idea {n}?", None)], NOV_3 + (n + 1) * DAY_MS)
    current = _conversation(project, [("user", "half marathon pace?", None)], NOV_3 + 20 * DAY_MS)
    found = _past(ws, {"query": "half marathon target pace"}, current)
    assert found.startswith("1 earlier conversation match") and history.short_id(old) in found
    assert "how it ended" in found and "Let's go with 5:35 per km" in found
    listed = _past(ws, {}, current)
    assert listed.startswith("13 earlier conversations; the newest 10:")
    assert history.short_id(old) not in listed and history.short_id(current) not in listed
    read = _past(ws, {"id": f"[{history.short_id(old)}]"}, current)
    assert read.count("] owner: ") == 2 and read.rstrip().endswith("you: 5:35 it is.")
    assert history.short_id(old) not in _past(ws, {"query": "pace"}, old)
    assert _past(ws, {"query": "Iceland trip"}, current).startswith("No earlier conversation")


def test_past_conversations_stay_out_of_runs_and_never_ask(ws, project):
    from core.inference.tools import is_always_safe_tool

    token = tools.activate(_context(ws, kind = "heartbeat"))
    try:
        assert "search_past_conversations" not in [t["function"]["name"] for t in tools.offered()]
    finally:
        tools.deactivate(token)
    assert _past(ws, {"query": "x"}, kind = "job").startswith("Error: search_past_conversations")
    assert is_always_safe_tool("search_past_conversations")


def test_trimmed_and_deleted_job_runs_take_their_threads(monkeypatch):
    from storage import studio_db

    clock = iter(range(1_000_000, 2_000_000, 10))
    monkeypatch.setattr(store, "now_ms", lambda: next(clock))
    monkeypatch.setattr(store, "RUN_HISTORY_LIMIT", 2)
    jobs.manage(
        {"action": "create", "title": "Check", "when": "every 30m", "prompt": "Check."}, "UTC"
    )
    job = store.get_job("check")
    threads = []
    for _ in range(4):
        run = store.request_run(job["id"])
        thread = str(uuid.uuid4())
        studio_db.upsert_chat_thread(
            {
                "id": thread,
                "title": "run",
                "modelType": "base",
                "modelId": "m",
                "archived": True,
                "createdAt": 1,
                "updatedAt": 1,
            }
        )
        store.start_run(run["id"], thread)
        store.finish_run(run["id"], "done", outcome = "nothing")
        threads.append(thread)
    assert [studio_db.get_chat_thread(t) is not None for t in threads] == [False, False, True, True]
    store.delete_job(job["id"])
    assert all(studio_db.get_chat_thread(t) is None for t in threads)
