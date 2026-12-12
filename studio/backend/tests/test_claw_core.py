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
from core.claw import jobs, memory, prompt, store, tools, workspace


@pytest.fixture()
def ws(tmp_path):
    directory = tmp_path / "workspace"
    (directory / "out").mkdir(parents = True)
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


def test_config_api_base_env_override(monkeypatch):
    monkeypatch.setenv(claw_config.API_BASE_ENV, "http://127.0.0.1:9/")
    assert claw_config.load_config()["telegram"]["api_base"] == "http://127.0.0.1:9"


def test_inbound_dedupes_redelivered_updates():
    first = store.add_inbound("tg:1:10", 1, 10, "hi", [], None, 1000)
    assert first is not None
    assert store.add_inbound("tg:1:10", 1, 10, "hi", [], None, 1000) is None
    assert [row["text"] for row in store.queued_inbound()] == ["hi"]
    store.mark_inbound([first["id"]], "running")
    assert store.queued_inbound() == []
    assert store.requeue_running_inbound() == 1
    assert len(store.queued_inbound()) == 1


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
    assert "resumed" in jobs.manage({"action": "enable", "name": "dailyquote"}, tz)
    assert "will run now" in jobs.manage({"action": "run_now", "name": "morning-news"}, tz)
    assert store.get_job("morning-news")["nextRunAt"] <= store.now_ms()
    listing = jobs.manage({"action": "list"}, tz)
    assert listing.startswith("morning-news: daily 09:00")
    assert "deleted" in jobs.manage({"action": "remove", "name": "morning-news"}, tz)
    assert store.get_job("morning-news") is None
    assert jobs.manage({"action": "list"}, tz) == "No jobs yet."


def test_job_tool_errors_are_actionable():
    tz = "UTC"
    assert "goal is required" in jobs.manage(
        {"action": "add", "name": "x", "schedule": "daily 09:00"}, tz
    )
    bad = jobs.manage(
        {"action": "add", "name": "x", "schedule": "whenever you like", "goal": "y"}, tz
    )
    assert bad.startswith("Error") and "daily" in bad
    assert "No job named" in jobs.manage({"action": "pause", "name": "ghost"}, tz)
    assert "unknown action" in jobs.manage(
        {"action": "explode", "name": "ghost"}, tz
    ) or "No job" in jobs.manage({"action": "explode", "name": "ghost"}, tz)
    assert "reserved" in jobs.manage(
        {"action": "add", "name": "heartbeat", "schedule": "every 30m", "goal": "y"}, tz
    )
    assert jobs.normalize_deliver(True) == "on_finding"
    assert jobs.normalize_deliver("silent") == "never"
    with pytest.raises(jobs.JobError):
        jobs.normalize_deliver("sometimes")


def test_due_jobs_skip_a_job_already_running():
    job = store.create_job(
        "a", "A", {"kind": "interval", "minutes": 30}, "UTC", "always", store.now_ms() - 1
    )
    assert [j["slug"] for j in store.due_jobs(store.now_ms())] == ["a"]
    run = store.create_run(job["id"], "schedule", None, "running")
    assert store.due_jobs(store.now_ms()) == []
    store.finish_run(run["id"], "succeeded", outcome = "nothing")
    assert [j["slug"] for j in store.due_jobs(store.now_ms())] == ["a"]
    assert store.last_run(job["id"])["outcome"] == "nothing"


def test_claw_tools_offered_only_to_registered_threads(ws):
    thread = str(uuid.uuid4())
    assert tools.offered(thread) is None
    assert tools.execute("remember", {"fact": "x"}, thread) is None
    tools.register(thread, _context(ws))
    try:
        names = [t["function"]["name"] for t in tools.offered(thread)]
        assert names == ["send_file", "remember", "job", "heartbeat", "claw_status"]
        assert "not available" in tools.execute(
            "job_done", {"notify": True, "message": "x"}, thread
        )
    finally:
        tools.unregister(thread)
    job_thread = str(uuid.uuid4())
    tools.register(job_thread, _context(ws, kind = "job", slug = "s"))
    try:
        assert [t["function"]["name"] for t in tools.offered(job_thread)] == [
            "send_file",
            "job_done",
        ]
        assert "not available" in tools.execute("job", {"action": "list"}, job_thread)
    finally:
        tools.unregister(job_thread)


def _png(path: Path, colours: bool) -> None:
    from PIL import Image

    image = Image.new("RGB", (64, 64), (255, 0, 0))
    if colours:
        for x in range(64):
            image.putpixel((x, x), (0, 0, 255))
    image.save(path)


def test_send_file_containment_and_flat_image_guard(ws, tmp_path):
    context = _context(ws)
    thread = str(uuid.uuid4())
    tools.register(thread, context)
    try:
        _png(ws / "out" / "good.png", colours = True)
        result = tools.execute("send_file", {"path": "out/good.png", "caption": "a plot"}, thread)
        assert result.startswith("Queued out/good.png (photo")
        assert context.files == [
            {"path": str((ws / "out" / "good.png").resolve()), "caption": "a plot"}
        ]
        assert "Already queued" in tools.execute("send_file", {"file": "out/good.png"}, thread)
        _png(ws / "out" / "red.png", colours = False)
        refused = tools.execute("send_file", {"path": "out/red.png"}, thread)
        assert refused.startswith("Not sent") and "#ff0000" in refused
        assert tools.execute("send_file", {"path": "out/red.png"}, thread).startswith("Queued")
        outside = tmp_path / "secret.txt"
        outside.write_text("x")
        blocked = tools.execute("send_file", {"path": str(outside)}, thread)
        assert "outside the workspace" in blocked and "cp" in blocked
        escape = tools.execute("send_file", {"path": "../secret.txt"}, thread)
        assert "outside the workspace" in escape
        missing = tools.execute("send_file", {"path": "out/nope.png"}, thread)
        assert "does not exist" in missing and "out/good.png" in missing
        (ws / "link.txt").symlink_to(outside)
        assert "outside the workspace" in tools.execute("send_file", {"path": "link.txt"}, thread)
    finally:
        tools.unregister(thread)


def test_send_file_full_access_copies_outside_files_in(ws, tmp_path):
    context = _context(ws, full_access = True)
    thread = str(uuid.uuid4())
    tools.register(thread, context)
    try:
        outside = tmp_path / "report.pdf"
        outside.write_bytes(b"%PDF-1.4 test")
        assert tools.execute("send_file", {"path": str(outside)}, thread).startswith("Queued")
        assert Path(context.files[0]["path"]) == (ws / "out" / "report.pdf").resolve()
    finally:
        tools.unregister(thread)


def test_remember_appends_under_inbox_and_dedupes(ws):
    workspace.seed_templates()
    thread = str(uuid.uuid4())
    tools.register(thread, _context(ws))
    try:
        assert tools.execute("remember", {"fact": "Prefers English, no emoji."}, thread).startswith(
            "Saved"
        )
        assert (
            tools.execute("remember", {"text": "Prefers English, no emoji."}, thread)
            == "Already in memory."
        )
    finally:
        tools.unregister(thread)
    text = (workspace.home() / "MEMORY.md").read_text()
    inbox = text.split("## Inbox", 1)[1]
    assert inbox.count("Prefers English, no emoji.") == 1


def test_job_done_writes_state_once(ws):
    context = _context(ws, kind = "job", slug = "price-watch")
    thread = str(uuid.uuid4())
    tools.register(thread, context)
    try:
        assert "message is required" in tools.execute("job_done", {"notify": True}, thread)
        ok = tools.execute(
            "job_done", {"notify": "false", "message": "", "state": "Checked up to 1e9."}, thread
        )
        assert ok.startswith("Recorded")
        assert context.job_done == {"notify": False, "message": "", "state": "Checked up to 1e9."}
        assert workspace.read_job_state("price-watch") == "Checked up to 1e9."
        assert "already called" in tools.execute(
            "job_done", {"notify": True, "message": "x"}, thread
        )
    finally:
        tools.unregister(thread)
    workspace.write_job_state("price-watch", "second")
    assert (
        workspace.job_dir("price-watch") / "STATE.prev.md"
    ).read_text().strip() == "Checked up to 1e9."


def test_heartbeat_add_and_fuzzy_done():
    workspace.seed_templates()
    assert workspace.heartbeat_tasks() == []
    assert workspace.heartbeat_add("Check the training run in out/train.log").startswith("Added")
    assert workspace.heartbeat_add("Watch disk space").startswith("Added")
    assert workspace.heartbeat_tasks() == [
        "Check the training run in out/train.log",
        "Watch disk space",
    ]
    assert workspace.heartbeat_done("training run").startswith("Marked done")
    assert workspace.heartbeat_tasks() == ["Watch disk space"]
    assert "no active task matches" in workspace.heartbeat_done("quarterly report")
    assert workspace.heartbeat_done("1").startswith("Marked done")
    text = (workspace.home() / "HEARTBEAT.md").read_text()
    assert "- [x] Check the training run" in text.split("## Done", 1)[1]


def test_system_prompt_is_byte_stable_and_has_persona():
    workspace.seed_templates()
    first = prompt.system_prompt("chat", "sandbox", "Europe/Berlin", "/w")
    second = prompt.system_prompt("chat", "sandbox", "Europe/Berlin", "/w")
    assert first == second
    assert "# SOUL.md" in first and "# MEMORY.md" in first and "GPU is not visible" in first
    job_prompt = prompt.system_prompt("job", "full", "UTC", "/w")
    assert (
        "job_done" in job_prompt
        and "# MEMORY.md" not in job_prompt
        and "including the GPU" in job_prompt
    )


def test_time_prefix_formats():
    # 2026-12-12 02:41 UTC, 08:11 in Kolkata
    sent = 1797043260000
    text = prompt.time_prefix(sent, "Asia/Kolkata", sent - (3 * 3600 + 12 * 60) * 1000)
    assert text.startswith("[") and "Asia/Kolkata (UTC+05:30)" in text
    assert "3 h 12 min since the previous message" in text
    assert "first message" in prompt.time_prefix(sent, "UTC", None)


def test_history_messages_text_only_and_merged():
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
    rows = [
        (
            "u1",
            None,
            "user",
            [{"type": "text", "text": "hello"}],
            {"claw": {"prefix": "[P1]", "modelText": "hello"}},
            10,
        ),
        (
            "u2",
            "u1",
            "user",
            [{"type": "text", "text": "again"}],
            {"claw": {"prefix": "[P2]", "modelText": "again"}},
            20,
        ),
        (
            "a1",
            "u2",
            "assistant",
            [
                {
                    "type": "tool-call",
                    "toolCallId": "c",
                    "toolName": "python",
                    "args": {},
                    "argsText": "{}",
                },
                {"type": "text", "text": "done"},
            ],
            {},
            30,
        ),
    ]
    studio_db.sync_chat_messages(
        thread,
        [
            {
                "id": i,
                "threadId": thread,
                "parentId": p,
                "role": r,
                "content": c,
                "metadata": m,
                "createdAt": t,
            }
            for i, p, r, c, m, t in rows
        ],
        return_rows = False,
    )
    history = prompt.history_messages(thread, None)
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
    assert prompt.history_messages(thread, None, with_tools = False)[-1] == {
        "role": "assistant",
        "content": "done",
    }
    assert prompt.history_messages(thread, "u2") == []


def test_memory_parse_and_split():
    history, facts = memory.parse_output(
        "<think>x</think>HISTORY: Trained a small model.\n\nFACTS:\n- Owner prefers short answers.\n- none\n"
    )
    assert history == "Trained a small model."
    assert facts == ["Owner prefers short answers."]
    assert memory.parse_output("Just some text")[0] == "Just some text"
    branch = [{"id": str(i), "role": "user" if i % 2 == 0 else "assistant"} for i in range(10)]
    fold, boundary = memory.split_for_consolidation(branch, None)
    assert [m["id"] for m in fold] == ["0", "1", "2", "3"] and boundary == "3"
    assert memory.split_for_consolidation(branch[:5], None) == ([], None)


def test_looks_like_error_and_repeat():
    assert jobs.looks_like_error("503 Loading model")
    assert jobs.looks_like_error("Error: connection refused")
    assert not jobs.looks_like_error("The render finished: 240 frames.")
    assert jobs.is_repeat("Render at 201/240 frames.", "render at 201/240 frames")
    assert not jobs.is_repeat("Render finished.", "Render at 201/240 frames.")


def test_strip_tool_notes():
    assert (
        prompt.strip_tool_notes("[tools used: terminal, send_file]\nHere it is.") == "Here it is."
    )
    assert prompt.strip_tool_notes("[Tools used: x]\n[tools used: y]\nok") == "ok"
    assert (
        prompt.strip_tool_notes("No note [tools used: x] inside")
        == "No note [tools used: x] inside"
    )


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
