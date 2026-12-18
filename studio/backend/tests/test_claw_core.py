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
    """The claw's workspace: the agent's working directory and the home of its own files."""
    directory = tmp_path / "workspace"
    (directory / "out").mkdir(parents = True)
    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(directory))
    # Conversations made here create the claw's project: keep it out of the real projects home.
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
    # A Telegram message can be withdrawn too; its row stays, so a redelivery is still known.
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


def test_a_job_run_limit_can_be_set_and_changed():
    tz = "UTC"
    created = jobs.manage(
        {"action": "add", "name": "proofs", "schedule": "every 2h", "goal": "x", "max_minutes": 45},
        tz,
    )
    assert "up to 45 min a run" in created
    assert store.get_job("proofs")["timeoutS"] == 45 * 60
    assert "up to 90 min" in jobs.manage(
        {"action": "update", "name": "proofs", "timeout": "90m"}, tz
    )
    assert store.get_job("proofs")["timeoutS"] == 90 * 60
    jobs.manage({"action": "update", "name": "proofs", "max_minutes": 600}, tz)
    assert store.get_job("proofs")["timeoutS"] == jobs.MAX_TIMEOUT_S
    bad = jobs.manage({"action": "update", "name": "proofs", "max_minutes": "long"}, tz)
    assert "max_minutes must be a number" in bad
    jobs.manage({"action": "add", "name": "plain", "schedule": "daily 09:00", "goal": "y"}, tz)
    assert store.get_job("plain")["timeoutS"] == 900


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
    # Not due again while that run is queued or running, even if the clock says so.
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
    assert store.requeue_running() == 0  # answered: a restart sends it, never answers again
    store.outbox_progress(pending["id"], pending["steps"], 1)
    assert store.pending_outbox()[0]["sent"] == 1
    store.outbox_done(pending["id"])
    assert store.outbox_count() == 0


def test_reports_queued_at_once_are_all_kept(monkeypatch):
    """Two job runs finishing together, or one finishing while the lane drains, each keep their
    report: the waiting list is read and written one caller at a time."""
    import threading
    import time

    from core.claw import conversation

    real_get = store.get_state

    def slow_get(key, default = None):
        value = real_get(key, default)
        if key == conversation.DELIVERIES_KEY:
            time.sleep(0.05)  # both callers read before either writes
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
    finding = "New paper on a faster attention kernel. " * 200  # stored and compared whole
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
        ]
        assert "not available" in tools.execute("job_done", {"notify": True, "message": "x"})
    finally:
        tools.deactivate(token)
    token = tools.activate(_context(ws, kind = "job", slug = "s"))
    try:
        assert [t["function"]["name"] for t in tools.offered()] == ["send_file", "job_done"]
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
        # The upload reads a private copy outside the workspace, not the workspace file.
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


def test_the_agents_files_are_in_its_workspace_and_its_edits_reach_the_prompts(ws):
    """The agent keeps its persona and memory files in its workspace and edits them with its
    file tools; the prompts show what it wrote. USER.md reaches jobs, MEMORY.md only chats."""
    created = workspace.seed_templates()
    assert {"SOUL.md", "USER.md", "MEMORY.md", "HEARTBEAT.md"} <= set(created)
    assert workspace.seed_templates() == []  # never overwritten
    (ws / "USER.md").write_text("# User\n\n- Language: French\n")  # as edit_file writes it
    (ws / "MEMORY.md").write_text("# Memory\n\n- The Heron project ships in March.\n")
    chat = prompt.system_prompt("chat", "sandbox", "UTC", str(ws))
    job = prompt.system_prompt("job", "sandbox", "UTC", str(ws))
    assert "Language: French" in chat and "Language: French" in job
    assert "Heron" in chat and "Heron" not in job
    (ws / "TOOLS.md").write_text("# Environment\n\n" + "- a note\n" * 2000)
    shown = dict(workspace.persona_sections(include_memory = False))["TOOLS.md"]
    assert shown.endswith("[TOOLS.md truncated at 4 KB; the rest is not shown]")


def test_a_link_in_place_of_a_file_is_never_followed(ws):
    """The workspace is writable from the sandbox: a file swapped for a link to a secret must not
    bring the secret into the prompt, nor take a write elsewhere."""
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
    assert workspace.heartbeat_done("disk space").startswith("Marked done")
    text = (Path(workspace.workspace_dir()) / "HEARTBEAT.md").read_text()
    assert "- [x] Check the training run" in text.split("## Done", 1)[1]


def test_system_prompt_is_byte_stable_and_has_persona():
    workspace.seed_templates()
    first = prompt.system_prompt("chat", "sandbox", "Europe/Berlin", "/w")
    second = prompt.system_prompt("chat", "sandbox", "Europe/Berlin", "/w")
    assert first == second
    assert "# SOUL.md" in first and "# MEMORY.md" in first and "GPU is not visible" in first
    # Text before a tool call reaches the owner at once (ClawService._live_text): the model is told.
    assert "before a tool call is shown to the owner right away" in first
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


def _thread(rows: list[tuple]) -> str:
    """A saved chat of (id, role, content, metadata) rows, each the parent of the next."""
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
    """Studio reads a thread's compaction boundary back from its last saved reply, as Chat saves
    it. Without it, every turn past the window would compact the conversation again."""
    import asyncio
    import json

    from core.inference.llama_cpp import _sticky_compaction_details
    from core.scheduled_tasks.scheduler import Answer, _ToolSteps, answer_parts

    fit = {"fits": True, "checkpoint": True, "boundary_messages": 4}
    lines = [
        "data: "
        + json.dumps({"choices": [], "context_truncated": {**fit, "checkpoint_started": True}}),
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "answer 2"}}]}),
        # A later pass of the same turn replays the epoch it started.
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


def test_looks_like_error():
    assert jobs.looks_like_error("503 Loading model")
    assert jobs.looks_like_error("Error: connection refused")
    assert not jobs.looks_like_error("The render finished: 240 frames.")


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


def test_send_file_sends_what_was_checked_even_if_swapped_afterwards(ws, tmp_path):
    """The agent may replace a queued file with a link to a secret before the upload."""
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
    """Studio prunes its staging cache after a day; a sent file stays for the window for 30 days,
    and one still waiting for Telegram stays until it is sent."""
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


def test_job_names_must_match_exactly():
    tz = "UTC"
    jobs.manage(
        {"action": "add", "name": "morning-news", "schedule": "daily 09:00", "goal": "news"}, tz
    )
    for action in ("delete", "pause", "update"):
        reply = jobs.manage({"action": action, "name": "morning-nwes", "focus": "x"}, tz)
        assert reply.startswith("Error: No job named 'morning-nwes'. Did you mean 'morning-news'?")
    job = store.get_job("morning-news")
    assert job is not None and job["enabled"]


def test_private_writes_work_without_fchmod(monkeypatch):
    """Windows Pythons before 3.13 have no os.fchmod."""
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
    # A tool planted links: a folder link and a file link inside the workspace.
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
    """Where the OS has no O_NOFOLLOW (Windows), the opened file must still be inside."""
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


def test_run_history_keeps_the_last_delivered_run_for_the_repeat_check():
    job = store.create_job("h", "H", {"kind": "interval", "minutes": 60}, "UTC", "on_finding", None)
    first = store.request_run(job["id"])
    store.finish_run(first["id"], "succeeded", message = "price above 100", deliver = (_entry(),))
    for _ in range(store.RUN_HISTORY_LIMIT + 5):
        run = store.request_run(job["id"])
        store.finish_run(
            run["id"], "succeeded", outcome = "finding-repeat", message = "price above 100"
        )
    assert len(store.recent_runs(job["id"], 1000)) == store.RUN_HISTORY_LIMIT + 1
    assert store.last_delivered_message(job["id"]) == "price above 100"


def test_a_job_that_would_never_run_is_refused(monkeypatch):
    """'in 20m' into the repeated hour of a clock change has no future run: it is refused."""
    monkeypatch.setattr(store, "now_ms", lambda: 1792889400000)  # 2026-10-25 00:50 UTC
    with pytest.raises(jobs.JobError, match = "no run in the future"):
        jobs.create("tea", "in 20m", "Remind me about the tea.", "always", "Europe/Berlin")
    assert store.get_job("tea") is None


def test_reasoning_is_replayed_with_its_tool_round():
    """Reasoning goes back with its tool round; Studio forwards it only where a backend needs it."""
    parts = [
        {"type": "reasoning", "text": "List the folder first."},
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "terminal",
            "args": {"command": "ls"},
            "result": "a.txt",
        },
        {"type": "reasoning", "text": "One file."},
        {"type": "text", "text": "There is one file."},
    ]
    first, tool, last = prompt._assistant_messages(parts, [0])
    assert first["tool_calls"] and first["reasoning_content"] == "List the folder first."
    assert tool["role"] == "tool"
    assert last == {
        "role": "assistant",
        "content": "There is one file.",
        "reasoning_content": "One file.",
    }


def test_provider_replay_data_goes_back_with_its_tool_round():
    """A call's extra_content and its round's saved reasoning items go back as Chat sends them."""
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
    """Consecutive rounds replay apart with their reasoning items; a round's calls stay together."""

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
    """A passing UNSLOTH_CLAW_TELEGRAM_API_BASE applies to this run only, never to claw.json."""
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


def test_notify_false_creates_a_job_that_never_delivers():
    jobs.manage(
        {"action": "add", "name": "quiet", "schedule": "every 1h", "goal": "g", "notify": False},
        "UTC",
    )
    assert store.get_job("quiet")["deliver"] == "never"
    jobs.manage({"action": "add", "name": "default", "schedule": "every 1h", "goal": "g"}, "UTC")
    assert store.get_job("default")["deliver"] == "on_finding"


def test_heartbeat_tasks_are_marked_done_by_text_not_position():
    """Positions shift once a task is done, so a second numbered done would hit the wrong task."""
    for task in ("Check the render", "Watch the GPU price", "Tell me when the upload ends"):
        workspace.heartbeat_add(task)
    assert workspace.heartbeat_done("2").startswith("Error: name the task by its text")
    workspace.heartbeat_done("render")
    workspace.heartbeat_done("GPU price")
    assert workspace.heartbeat_tasks() == ["Tell me when the upload ends"]


def test_jobs_list_reads_on_a_phone(monkeypatch):
    """Active jobs first with their next run; a paused one shows no stale next run; plain words."""
    now = 1773144000000  # Tue 2026-03-10 12:00 UTC
    monkeypatch.setattr(store, "now_ms", lambda: now)
    for name, schedule, deliver in (
        ("digest", "daily 07:00", "always"),
        ("watch", "every 30m", "on_finding"),
    ):
        jobs.manage(
            {"action": "add", "name": name, "schedule": schedule, "goal": "g", "deliver": deliver},
            "UTC",
        )
    jobs.manage({"action": "pause", "name": "digest"}, "UTC")
    text = jobs.list_text()
    assert text.splitlines() == [
        "**Jobs** · 1 on, 1 paused",
        "- **watch** · every 30 min",
        "  _sends findings · next today 12:30_",
        "- **digest** · daily 07:00",
        "  _always sends · paused_",
    ]
    running = [{"status": "running", "startedAt": now - 120e3, "createdAt": now - 130e3}]
    monkeypatch.setattr(store, "recent_runs", lambda job_id, n: running)
    assert "  _sends findings · next today 12:30 · running since today 11:58_" in jobs.list_text()
    assert jobs._when(now - 86400e3, "UTC") == "yesterday 12:00"
    assert jobs._when(now + 3 * 86400e3, "UTC") == "Fri 12:00"
    assert jobs._when(now - 9 * 86400e3, "UTC") == "Sun 1 Mar 12:00"


def test_only_a_word_for_word_repeat_is_held_back():
    """Only the same words again are a repeat: a changed word or number can be the news."""
    low = "Disk space is low: only 10 GB remains on the training volume."
    assert jobs.is_repeat(low.upper().replace(":", ""), low)
    assert not jobs.is_repeat(low.replace("10 GB", "1 GB"), low)
    assert not jobs.is_repeat(low.replace("only", "just"), low)
    assert not jobs.is_repeat("Portfolio change: -5%", "Portfolio change: +5%")
    assert not jobs.is_repeat("Deployment: ❌", "Deployment: ✅")
    assert jobs.is_repeat("Deployment: ⚠️!", "deployment ⚠")
    assert not jobs.is_repeat("", "") and not jobs.is_repeat(low, None)


def test_tool_steps_report_a_text_when_the_model_moves_on_to_a_tool():
    from core.scheduled_tasks.scheduler import _ToolSteps

    seen = []
    steps = _ToolSteps(seen.append)
    steps._delta({"content": "Checking the disk."})
    assert seen == []
    steps._tool_event({"type": "tool_start", "tool_call_id": "c1", "tool_name": "terminal"})
    steps._delta({"content": "12G free."})
    assert seen == ["Checking the disk."] and steps.text == "12G free."


DAY_MS = 24 * 3600 * 1000
NOV_3 = 1793750400000  # 2026-11-03 00:00 UTC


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
    """A claw conversation of (role, content, metadata) rows, a minute apart."""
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
    """Search reaches every earlier conversation, not only recent ones, and the best match shows
    how it ended: the owner's decision came after the words searched for."""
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
    assert history.short_id(old) not in _past(ws, {"query": "pace"}, old)  # the current one
    assert _past(ws, {"query": "Iceland trip"}, current).startswith("No earlier conversation")


def test_past_conversations_search_reports_and_commands_not_runs_or_tool_output(ws, project):
    """A job's report delivered into a conversation is found there, and so is the command a reply
    ran; the job's own run thread (archived) and tool results are not."""
    delivery = {"claw": {"delivery": {"kind": "finding", "job": "backup-check", "jobKind": "job"}}}
    call = {
        "type": "tool-call",
        "toolCallId": "c1",
        "toolName": "terminal",
        "args": {"command": "python out/rename_receipts.py inbox/receipts"},
        "result": "renamed zebra.txt",
    }
    thread = _conversation(
        project,
        [
            ("user", "Rename my receipts", None),
            ("assistant", [call, {"type": "text", "text": "Done."}], None),
            ("assistant", "Backup FAILED: the NAS disk is full", delivery),
        ],
        NOV_3,
    )
    _conversation(
        project,
        [("user", "Check the NAS backup", None), ("assistant", "NAS run notes", None)],
        NOV_3,
        archived = True,
    )
    report = _past(ws, {"query": "NAS backup"})
    assert report.startswith("1 earlier conversation match")
    assert "job backup-check report: Backup FAILED" in report and "run notes" not in report
    script = _past(ws, {"query": "rename_receipts"})
    assert history.short_id(thread) in script and "out/rename_receipts.py" in script
    assert _past(ws, {"query": "zebra"}).startswith("No earlier conversation mentions")


def test_past_conversations_stay_out_of_runs_and_never_ask(ws, project):
    from core.inference.tools import is_always_safe_tool

    token = tools.activate(_context(ws, kind = "heartbeat"))
    try:
        assert "search_past_conversations" not in [t["function"]["name"] for t in tools.offered()]
    finally:
        tools.deactivate(token)
    assert _past(ws, {"query": "x"}, kind = "job").startswith("Error: search_past_conversations")
    assert is_always_safe_tool("search_past_conversations")


def test_past_conversations_results_stay_bounded(ws, project):
    words = "word " * 3000
    roles = ("user", "assistant")
    long = _conversation(
        project, [(roles[n % 2], f"budget {n} {words}", None) for n in range(40)], NOV_3
    )
    for n in range(10):
        _conversation(project, [("user", "budget " + words, None)], NOV_3 + (n + 1) * DAY_MS)
    found = history.search("budget", None, "UTC")
    assert len(found) < 5000 and "11 earlier conversations match" in found and "the best 5" in found
    read = history.read(history.short_id(long), None, "UTC")
    assert len(read) < history.READ_CHARS + 300 and "messages not shown" in read
    assert "budget 39 " in read and "budget 0 " in read
    part = history.read(history.short_id(long), None, "UTC", "budget 7")
    assert len(part) < history.READ_MATCH_CHARS + 300
    assert history.read("ffff", None, "UTC").startswith("No earlier conversation has the id")


def test_past_conversations_match_unspaced_scripts(ws, project):
    _conversation(project, [("user", "明天去京都的酒店是哪家", None)], NOV_3)
    assert "京都的酒店" in history.search("京都", None, "UTC")
