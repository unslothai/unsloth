# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import fitz
import pytest
from PIL import Image

from core.claw import config as claw_config
from core.claw import (
    conversation,
    delivery,
    history,
    jobs,
    prompt,
    service,
    store,
    tools,
    workspace,
)
from core.claw import files as claw_files
from core.inference import file_history
from core.inference.llama_cpp import _sticky_compaction_details
from core.inference.tools import is_always_safe_tool
from core.scheduled_tasks.scheduler import Answer, _ToolSteps, answer_parts
from storage import studio_db
from utils.paths.path_utils import _prune_open_staging
from utils.paths.storage_roots import cache_root

BERLIN = "Europe/Berlin"
HALF_HOURLY = {"kind": "interval", "minutes": 30}


@pytest.fixture(autouse = True)
def ws(tmp_path, monkeypatch):
    directory = tmp_path / "workspace"
    (directory / "out").mkdir(parents = True)
    monkeypatch.setattr(workspace, "workspace_dir", lambda: str(directory))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    return directory


@contextlib.contextmanager
def _claw(ws, **fields):
    defaults = {"kind": "chat", "workspace": str(ws), "full_access": False, "timezone": BERLIN}
    context = tools.ClawContext(**{**defaults, **fields})
    token = tools.activate(context)
    try:
        yield context
    finally:
        tools.deactivate(token)


def _send(path, **args):
    return tools.execute("send_file", {"path": str(path), **args})


def _manage(action, **args):
    return jobs.manage({"action": action, **args}, BERLIN)


def _say(text):
    return [{"type": "text", "text": text}]


def _thread(rows, **fields):
    thread, created = str(uuid.uuid4()), fields.setdefault("createdAt", 1)
    base = {"title": "t", "modelType": "base", "modelId": "m", "updatedAt": created}
    studio_db.upsert_chat_thread({"id": thread, **base, **fields})
    messages = [
        {
            "id": f"{thread}-{n}",
            "threadId": thread,
            "parentId": f"{thread}-{n - 1}" if n else None,
            "role": role,
            "content": _say(content) if isinstance(content, str) else content,
            "metadata": metadata,
            "createdAt": created + 60_000 * n,
        }
        for n, (role, content, metadata) in enumerate(rows)
    ]
    studio_db.sync_chat_messages(thread, messages, return_rows = False)
    return thread


@pytest.mark.parametrize("fchmod", [True, False])
def test_config_and_token_are_private_and_the_token_is_redacted(monkeypatch, fchmod):
    if not fchmod:
        monkeypatch.delattr(os, "fchmod", raising = False)
    config = claw_config.load_config()
    assert config["access"] == "sandbox"
    config["telegram"].update(owner_user_id = 5, owner_chat_id = 5)
    for path in (claw_config.save_config(config), claw_config.save_token("123:abc")):
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert claw_config.is_paired(claw_config.load_config())
    assert claw_config.load_token() == "123:abc"
    assert claw_config.redact("url bot123:abc/getMe", "123:abc") == "url bot<token>/getMe"


def test_saving_settings_keeps_the_stored_endpoint(monkeypatch):
    claw_config.save_config({"telegram": {"api_base": "https://stored.example"}})
    monkeypatch.setenv(claw_config.API_BASE_ENV, "http://127.0.0.1:9")
    assert claw_config.load_config()["telegram"]["api_base"] == "http://127.0.0.1:9"
    claw = service.ClawService(None)
    claw.config = {"heartbeat": {"enabled": True, "every_minutes": 30}}
    claw.persist_config()
    monkeypatch.delenv(claw_config.API_BASE_ENV)
    saved = claw_config.load_config()
    assert saved["telegram"]["api_base"] == "https://stored.example"
    assert saved["heartbeat"]["enabled"]


def _tg(bot, chat, update, text):
    ids = {"thread_id": "t", "bot_id": bot, "chat_id": chat}
    return store.add_inbound("telegram", f"tg:{bot}:{update}", text, [], sent_at = update, **ids)


def _queued(*pairing):
    return [row["text"] for row in store.queued_inbound(pairing or None)]


def _entry(**step):
    return {"channel": "telegram", "bot_id": 7, "chat_id": 1, "source": "test", "steps": [step]}


def test_an_inbound_is_answered_once_across_redelivery_and_restart():
    first = _tg(7, 1, 10, "hi")
    assert _tg(7, 1, 10, "hi") is None and _queued(7, 1) == ["hi"]
    store.mark_inbound([first["id"]], "running")
    assert _queued(7, 1) == []
    assert store.requeue_running() == 1 and _queued(7, 1) == ["hi"]
    store.mark_inbound([first["id"]], "running")
    store.record_answer([first["id"]], [_entry(html = "hello")])
    assert store.requeue_running() == 0
    (pending,) = store.pending_outbox()
    assert pending["steps"] == [{"html": "hello"}] and pending["sent"] == 0
    store.outbox_progress(pending["id"], pending["steps"], 1)
    assert store.pending_outbox()[0]["sent"] == 1
    store.outbox_done(pending["id"])
    assert store.outbox_count() == 0


def test_inbound_is_scoped_to_the_pairing_except_from_the_window():
    rows = [_tg(7, 1, 1, "mine"), _tg(7, 2, 2, "other chat"), _tg(8, 1, 3, "other bot")]
    assert _queued(7, 1) == ["mine"]
    store.mark_inbound([row["id"] for row in rows], "failed")
    assert store.requeue_failed("t", (7, 2)) == 1
    assert (_queued(7, 1), _queued(7, 2), _queued(8, 1)) == ([], ["other chat"], [])
    window = store.add_inbound("studio", "studio:a", "window", [], sent_at = 5)
    phone = _tg(7, 1, 6, "phone")
    assert _queued() == ["window"] and _queued(7, 1) == ["window", "phone"]
    assert store.remove_queued(window["id"]) == "removed"
    assert store.remove_queued(phone["id"]) == "removed"
    assert _queued(7, 1) == [] and store.inbound_by_key("tg:7:6")["status"] == "removed"
    assert store.remove_queued(phone["id"]) == "unknown"
    taken = _tg(7, 1, 7, "taken")
    store.mark_inbound([taken["id"]], "running")
    assert store.remove_queued(taken["id"]) == "started"


def test_job_tool_add_update_pause_resume_delete():
    _manage("create", title = "Morning News", when = "daily 09:00", prompt = "Send the news.")
    job = store.get_job("morning-news")
    assert job["schedule"] == {"kind": "daily", "time": "09:00"}
    assert job["nextRunAt"] > store.now_ms()
    assert workspace.read_job_goal("morning-news") == ("Send the news.", "")
    assert "Error" in _manage("add", name = "morning news", schedule = "daily 10:00", goal = "x")
    _manage("update", name = "morning-news", focus = "AI news only", notify = "always")
    assert workspace.read_job_goal("morning-news") == ("Send the news.", "AI news only")
    assert store.get_job("morning-news")["deliver"] == "always"
    _manage("disable", name = "morning-news")
    assert not store.get_job("morning-news")["enabled"]
    assert "resumed" in _manage("enable", name = "morning-news")
    _manage("run_now", name = "morning-news")
    assert [run["source"] for run in store.queued_runs()] == ["manual"]
    assert "- **morning-news** · daily 09:00" in _manage("list")
    assert "deleted" in _manage("remove", name = "morning-news")
    assert store.get_job("morning-news") is None and _manage("list") == "No jobs yet."


def test_a_long_goal_is_kept_whole_and_one_too_long_to_show_is_refused():
    goal = "\n".join(f"step {i}" for i in range(2000))
    workspace.write_job_goal("long", goal)
    workspace.set_job_focus("long", "now this")
    assert workspace.read_job_goal("long") == (goal, "now this")
    refused = _manage("add", name = "big", schedule = "every 1h", goal = "x" * 9000)
    assert refused.startswith("Error: goal is too long") and store.get_job("big") is None


def test_claiming_a_due_job_queues_its_run_with_the_schedule_advance():
    def claim(next_run):
        return store.claim_due_runs(store.now_ms(), lambda job: next_run)

    job = store.create_job("a", "A", HALF_HOURLY, "UTC", "always", store.now_ms() - 1)
    assert claim(store.now_ms() + 1_800_000) == 1
    (run,) = store.queued_runs()
    assert run["jobId"] == job["id"] and run["source"] == "schedule"
    assert store.get_job("a")["nextRunAt"] > store.now_ms()
    store.update_job(job["id"], nextRunAt = store.now_ms() - 1)
    assert claim(None) == 0
    store.start_run(run["id"], None)
    assert claim(None) == 0
    store.finish_run(run["id"], "succeeded", outcome = "nothing")
    assert claim(None) == 1 and store.get_job("a")["nextRunAt"] is None


def test_reports_queued_at_once_are_all_kept(monkeypatch):
    real_get = store.get_state

    def slow_get(key, default = None):
        value = real_get(key, default)
        if key == conversation.DELIVERIES_KEY:
            time.sleep(0.05)
        return value

    monkeypatch.setattr(store, "get_state", slow_get)
    store.set_state(conversation.DELIVERIES_KEY, [{"id": "a"}])
    queue = conversation.Conversation.queue_deliveries
    calls = [(queue, [{"id": "b"}]), (queue, [{"id": "c"}]), (conversation._drop_written, ["a"])]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda call: call[0](call[1]), calls))
    assert {item["id"] for item in real_get(conversation.DELIVERIES_KEY)} == {"b", "c"}


def test_repeat_check_compares_with_the_last_message_queued_for_the_owner():
    job = store.create_job("j", "J", HALF_HOURLY, "UTC", "always", None)
    finding = "New paper on a faster attention kernel. " * 200
    first = store.request_run(job["id"])
    store.finish_run(first["id"], "succeeded", message = finding, deliver = (_entry(html = "x"),))
    second = store.request_run(job["id"])
    store.finish_run(second["id"], "succeeded", outcome = "nothing", message = "quiet")
    assert store.last_delivered_message(job["id"]) == finding
    assert store.recent_runs(job["id"], 1)[0]["delivered"] is False


@pytest.mark.parametrize(
    "kind, present, absent",
    [
        ("chat", "search_past_conversations", ["job_done"]),
        ("job", "job_done", ["job", "search_past_conversations"]),
        ("heartbeat", "job_done", ["job", "search_past_conversations"]),
    ],
)
def test_claw_tools_are_offered_by_kind_and_only_inside_a_claw_request(ws, kind, present, absent):
    assert tools.offered() is None and tools.execute("job", {"action": "list"}) is None
    with _claw(ws, kind = kind, job_slug = "s"):
        names = [tool["function"]["name"] for tool in tools.offered()]
        assert "send_file" in names and present in names
        for name in absent:
            assert name not in names
            assert "not available" in tools.execute(name, {"action": "list"})


def test_send_file_containment_and_flat_image_guard(ws, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("TOKEN")
    image = Image.new("RGB", (64, 64), (255, 0, 0))
    image.save(ws / "out" / "red.png")
    for x in range(64):
        image.putpixel((x, x), (0, 0, 255))
    good = ws / "out" / "good.png"
    image.save(good)
    with _claw(ws) as context:
        assert _send("out/good.png", caption = "a plot").startswith("Queued out/good.png (photo")
        [queued] = context.files
        assert queued["caption"] == "a plot" and queued["source"] == "out/good.png"
        assert "Already queued" in tools.execute("send_file", {"file": "out/good.png"})
        refused = _send("out/red.png")
        assert refused.startswith("Not sent") and "#ff0000" in refused
        assert _send("out/red.png").startswith("Queued")
        (ws / "link.txt").symlink_to(outside)
        for path in (outside, "../secret.txt", "link.txt"):
            assert "outside the workspace" in _send(path)
        missing = _send("out/nope.png")
        assert "does not exist" in missing and "out/good.png" in missing
        staged, checked = Path(queued["path"]), good.read_bytes()
        good.unlink()
        good.symlink_to(outside)
        assert ws.resolve() not in staged.resolve().parents and staged.read_bytes() == checked
    with _claw(ws, full_access = True) as context:
        assert _send(outside).startswith("Queued")
        assert Path(context.files[0]["path"]).read_text() == "TOKEN"
    # Kept in out/ too, once however often it is sent, and again when it changed.
    for text, kept in (("TOKEN", ["secret.txt"]), ("NEW", ["secret-1.txt", "secret.txt"])):
        outside.write_text(text)
        with _claw(ws, full_access = True):
            _send(outside)
        assert sorted(path.name for path in (ws / "out").glob("secret*")) == kept


def test_a_queued_file_outlives_studios_staging_cache_until_it_is_sent(ws):
    with _claw(ws) as context:
        for name in ("waiting.txt", "sent.txt"):
            (ws / "out" / name).write_text(name)
            assert _send(f"out/{name}").startswith("Queued")
    waiting, sent = (Path(item["path"]) for item in context.files)
    store.queue_outbox(_entry(file = str(waiting), caption = ""))
    long_ago = os.path.getmtime(waiting) - 31 * 24 * 3600
    staging = cache_root() / "open-staging"
    for folder in [*staging.iterdir(), waiting.parent, sent.parent]:
        os.utime(folder, (long_ago, long_ago))
    _prune_open_staging(staging)
    delivery.prune_sent_files()
    assert waiting.read_text() == "waiting.txt" and not sent.exists()


def test_a_link_in_place_of_a_persona_file_is_never_followed(ws):
    workspace.seed_templates()
    secret, elsewhere = ws.parent / "secret.txt", ws.parent / "elsewhere.md"
    secret.write_text("TOKEN-123")
    heartbeat = ws / workspace.HEARTBEAT_FILE
    for path, target in {ws / "SOUL.md": secret, heartbeat: elsewhere}.items():
        path.unlink()
        path.symlink_to(target)
    assert "TOKEN-123" not in prompt.system_prompt("chat", "sandbox", "UTC", str(ws))
    workspace.heartbeat_add("Check the cluster")
    assert not elsewhere.exists() and "cluster" in heartbeat.read_text()


def test_uploads_never_replace_workspace_files(ws):
    inbox = ws / "inbox" / "d"
    inbox.mkdir(parents = True)
    (inbox / "report.pdf.txt").write_text("the owner's notes")
    (inbox / "report.pdf").write_text("an older upload")
    with fitz.open() as document:
        document.new_page().insert_text((72, 72), "quarterly numbers")
        saved = workspace.write_new_file("inbox/d/report.pdf", document.tobytes())
    assert saved == "inbox/d/report-1.pdf"
    info = claw_files.describe_file(saved, (ws / saved).read_bytes(), "application/pdf")
    assert (inbox / "report.pdf.txt").read_text() == "the owner's notes"
    assert (inbox / "report.pdf").read_text() == "an older upload"
    assert "Its text is in inbox/d/report-1.pdf.txt" in info["note"]
    assert "quarterly numbers" in (inbox / "report-1.pdf.txt").read_text()


@pytest.mark.parametrize("nofollow", [True, False])
def test_workspace_reads_and_writes_do_not_follow_links(ws, tmp_path, monkeypatch, nofollow):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.png"
    secret.write_bytes(b"\x89PNG private")
    pics = ws / "pics"
    pics.mkdir()
    (pics / "photo.png").symlink_to(secret)
    (pics / "mine.png").write_bytes(b"mine")
    if nofollow:
        (ws / "inbox").symlink_to(outside, target_is_directory = True)
        with pytest.raises(OSError):
            workspace.write_new_file("inbox/d/a.txt", b"x")
        assert list(outside.iterdir()) == [secret]
        assert workspace.write_new_file("pics/photo.png", b"new") == "pics/photo-1.png"
        assert secret.read_bytes() == b"\x89PNG private"
    else:
        monkeypatch.setattr(file_history, "DIR_FD_WALK", False)
        monkeypatch.delattr(os, "O_NOFOLLOW")
    with pytest.raises(OSError):
        workspace.read_file("pics/photo.png", 1 << 20)
    assert workspace.read_file("pics/mine.png", 1 << 20) == b"mine"
    images = [{"path": "pics/photo.png", "mime": "image/png"}]
    assert claw_files.with_images("look", images, str(ws)) == _say("look")


def test_job_done_writes_state_once(ws):
    with _claw(ws, kind = "job", job_slug = "price-watch") as context:
        assert "message is required" in tools.execute("job_done", {"notify": True})
        done = {"notify": "false", "message": "", "state": "Checked up to 1e9."}
        assert tools.execute("job_done", done).startswith("Recorded")
        assert context.job_done == {**done, "notify": False}
        assert workspace.read_job_state("price-watch") == "Checked up to 1e9."
        assert "already called" in tools.execute("job_done", {"notify": True, "message": "x"})
    workspace.write_job_state("price-watch", "second")
    previous = workspace.job_dir("price-watch") / "STATE.prev.md"
    assert previous.read_text().strip() == "Checked up to 1e9."


def test_history_messages_merge_owner_turns_and_replay_tools():
    call = {"type": "tool-call", "toolCallId": "c", "toolName": "python", "argsText": "{}"}
    thread = _thread(
        [
            ("user", "hello", {"claw": {"prefix": "[P1]", "modelText": "hello"}}),
            ("user", "again", {"claw": {"prefix": "[P2]", "modelText": "again"}}),
            ("assistant", [call, *_say("done")], {}),
        ]
    )
    calls = [{"id": "c", "type": "function", "function": {"name": "python", "arguments": "{}"}}]
    messages = prompt.history_messages(thread)
    assert messages == [
        {"role": "user", "content": "[P1]\nhello\n\n[P2]\nagain"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c", "name": "python", "content": "(no output)"},
        {"role": "assistant", "content": "done"},
    ]
    assert prompt.has_tool_history(messages)
    assert prompt.history_messages(thread, with_tools = False) == [messages[0], messages[-1]]


def test_a_compacted_reply_keeps_the_epoch_studio_started():
    def truncated(started):
        fit = {"fits": True, "checkpoint": True, "boundary_messages": 4}
        return {"choices": [], "context_truncated": {**fit, "checkpoint_started": started}}

    delta = {"choices": [{"index": 0, "delta": {"content": "assistant 2"}}]}
    frames = [truncated(True), delta, truncated(False)]
    lines = [*(f"data: {json.dumps(frame)}" for frame in frames), "data: [DONE]"]
    steps = _ToolSteps()

    async def stream():
        for line in lines:
            yield line

    async def relay():
        return [line async for line in steps.relay(stream())]

    assert asyncio.run(relay()) == lines
    answer = Answer(content = steps.text, reasoning = "", model = "m", replay = steps.replay)
    parts, metadata = answer_parts(answer, {"claw": {}}, "m", "m", 1, 2)
    assert metadata["contextTruncation"]["checkpoint_started"] is True

    texts = [(role, f"{role} {n}") for n in range(3) for role in ("user", "assistant")]
    rows = [(role, text, {}) for role, text in texts[:-1]]
    thread = _thread([*rows, ("assistant", parts, metadata)])
    wire = [{"role": role, "content": text} for role, text in [*texts, ("user", "user 3")]]
    assert _sticky_compaction_details(thread, wire, context_policy = "checkpoint")[:2] == (4, True)


def test_replayed_tool_calls_are_verbatim_and_valid_json():
    code, result = "print('x')\n" * 400, {"text": "a b", "images": []}
    calls = [
        {"args": {"code": code}, "argsText": "{bad json", "result": "y" * 5000},
        {"argsText": '{"command": "ls"}', "result": result},
        {"argsText": "not json at all"},
    ]
    parts = [{"type": "tool-call", "toolName": "x", **call} for call in calls]
    first, *results, last = prompt._assistant_messages([*parts, *_say("final")], [0])
    sent = [json.loads(call["function"]["arguments"]) for call in first["tool_calls"]]
    assert sent == [{"code": code}, {"command": "ls"}, {}]
    assert [m["content"] for m in results] == ["y" * 5000, "a b", "(no output)"]
    assert {m["role"] for m in results} == {"tool"} and last["role"] == "assistant"


def test_tool_rounds_stay_apart_and_keep_their_provider_data():
    signature = {"google": {"thought_signature": "sig-1"}}

    def call(call_id, round_id):
        provenance = {"source": "local", "round_id": round_id}
        part = {"type": "tool-call", "toolCallId": call_id, "toolName": "terminal", "result": "ok"}
        return {**part, "extra_content": signature, "provenance": provenance}

    metadata = {"openaiResponsesReasoning": {"byToolCall": {"a": ["ra"], "c": ["rc"]}}}
    parts = [call("a", 0), call("b", 0), call("c", 1), *_say("Done.")]
    replay = prompt._assistant_messages(parts, [0], metadata)
    assert [m["role"][0] for m in replay] == list("attata")
    rounds = [m for m in replay if m.get("tool_calls")]
    assert [[c["id"] for c in m["tool_calls"]] for m in rounds] == [["a", "b"], ["c"]]
    assert all(c["extra_content"] == signature for m in rounds for c in m["tool_calls"])
    assert [m["extra_content"]["openai_responses_reasoning"] for m in rounds] == [["ra"], ["rc"]]
    assert "extra_content" not in prompt._assistant_messages(parts, [0])[0]


def test_a_long_memory_file_keeps_its_newest_lines_and_says_what_is_hidden(ws):
    memory = ws / "MEMORY.md"
    memory.write_text("# Memory\n" + "\n".join(f"- fact {i} " + "x" * 40 for i in range(400)))
    shown = dict(workspace.persona_sections(True))["MEMORY.md"]
    assert "- fact 0 " in shown and "- fact 399 " in shown and "- fact 200 " not in shown
    assert "its middle is not shown" in shown and "edit_file" in shown
    assert len(shown.encode()) < workspace.MEMORY_CAP + 300
    memory.write_text("x" * 7500)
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


def test_an_edit_that_overfills_memory_tells_the_model(ws):
    for name in ("MEMORY.md", "notes.md"):
        (ws / name).write_text("y" * 9000)
    with _claw(ws):
        assert "over the 8 KB you are shown" in tools.after_edit({"path": "MEMORY.md"}, "Edited ./")
        assert tools.after_edit({"path": "notes.md"}, "Edited ./") == "Edited ./"
        assert tools.after_edit({"path": "MEMORY.md"}, "Error: no match") == "Error: no match"
    assert tools.after_edit({"path": "MEMORY.md"}, "Edited ./") == "Edited ./"


def test_heartbeat_tasks_are_done_by_text_and_do_not_pile_up(ws):
    for task in ("Check the render", "Watch the GPU price", "Tell me when the upload ends"):
        workspace.heartbeat_add(task)
    assert workspace.heartbeat_done("2").startswith("Error: name the task by its text")
    workspace.heartbeat_done("render")
    workspace.heartbeat_done("GPU price")
    assert workspace.heartbeat_tasks() == ["Tell me when the upload ends"]
    for i in range(workspace.HEARTBEAT_DONE_KEEP + 5):
        workspace.heartbeat_add(f"task number {i} of many")
        workspace.heartbeat_done(f"task number {i} of many")
    text = (ws / "HEARTBEAT.md").read_text()
    assert text.count("- [x]") == workspace.HEARTBEAT_DONE_KEEP
    assert "task number 4 of" not in text and "task number 24 of" in text
    assert workspace.heartbeat_tasks() == ["Tell me when the upload ends"]


@pytest.mark.parametrize(
    "clock, start, end, until",
    [
        ("23:30", "22:00", "07:00", "07:00"),
        ("06:59", "22:00", "07:00", "07:00"),
        ("07:00", "22:00", "07:00", None),
        ("13:00", "12:00", "14:30", "14:30"),
        ("23:30", "22:00", None, None),
        ("23:30", "22:00", "22:00", None),
    ],
)
def test_quiet_hours(clock, start, end, until):
    hour, minute = map(int, clock.split(":"))
    at = datetime(2026, 12, 21, hour, minute, tzinfo = ZoneInfo(BERLIN))
    config = {"quiet_start": start, "quiet_end": end}
    ends = jobs.quiet_until(config, BERLIN, int(at.timestamp() * 1000))
    assert (ends and store.local_time(ends, BERLIN).strftime("%H:%M")) == until
    assert until is None or 0 < ends / 1000 - at.timestamp() < 24 * 3600


def test_finished_one_time_jobs_are_done_then_removed():
    _manage("add", name = "ping", schedule = "in 20m", goal = "g")
    job = store.get_job("ping")
    store.update_job(job["id"], nextRunAt = None)
    run = store.request_run(job["id"])
    store.finish_run(run["id"], "succeeded", outcome = "nothing")
    assert "1 done" in jobs.list_text() and "next" not in jobs.list_text()
    assert "new schedule" in _manage("resume", name = "ping")
    assert jobs.prune_finished() == 0
    with store.connect() as conn:
        age = (jobs.FINISHED_KEEP_MS + 1,)
        conn.execute("UPDATE claw_job_runs SET finished_at = finished_at - ?", age)
    assert jobs.prune_finished() == 1 and store.get_job("ping") is None


def test_tables_from_before_retries_get_the_new_columns():
    with studio_db.connection() as conn:
        for statement in store._SCHEMA:
            conn.execute(statement)
    store._schema_ready.clear()
    store.request_run(store.create_job("old", "Old", HALF_HOURLY, "UTC", "always", None)["id"])
    (run,) = store.queued_runs()
    assert run["attempt"] == 0 and run["retryAt"] is None and run["restarts"] == 0


def test_trimmed_and_deleted_job_runs_take_their_threads(monkeypatch):
    clock = iter(range(1_000_000, 2_000_000, 10))
    monkeypatch.setattr(store, "now_ms", lambda: next(clock))
    monkeypatch.setattr(store, "RUN_HISTORY_LIMIT", 2)
    job = store.create_job("check", "Check", HALF_HOURLY, "UTC", "always", None)
    threads = [_thread([], archived = True) for _ in range(4)]
    for thread in threads:
        run = store.request_run(job["id"])
        store.start_run(run["id"], thread)
        store.finish_run(run["id"], "done", outcome = "nothing")
    assert [studio_db.get_chat_thread(t) is not None for t in threads] == [False, False, True, True]
    store.delete_job(job["id"])
    assert all(studio_db.get_chat_thread(t) is None for t in threads)


def test_past_conversations_find_an_old_decision_in_chat_only(ws):
    project = str(uuid.uuid4())
    base = {"id": project, "name": "Claw", "system": "claw", "createdAt": 1, "updatedAt": 1}
    fields = {"instructions": "", "mcpServerIds": None, "archived": False}
    studio_db.upsert_chat_project({**base, **fields})
    store.set_state(workspace.PROJECT_STATE_KEY, project)
    day_ms, start = 24 * jobs.HOUR_MS, 1793750400000

    def talk(day, *texts):
        rows = [(("user", "assistant")[n % 2], text, None) for n, text in enumerate(texts)]
        return _thread(rows, createdAt = start + day * day_ms, projectId = project)

    def past(thread, **args):
        with _claw(ws, thread_id = thread):
            return tools.execute("search_past_conversations", args)

    old = talk(
        0,
        "I signed up for the half marathon. What target pace is realistic?",
        "With a 52:00 10k, about 5:10 per km is a solid half marathon target.",
        "Let's go with 5:35 per km then, a finish around 1:58.",
        "5:35 it is.",
    )
    for n in range(12):
        talk(n + 1, f"Pasta idea {n}?")
    current = talk(20, "half marathon pace?")
    old_id = history.short_id(old)
    found = past(current, query = "half marathon target pace")
    assert found.startswith("1 earlier conversation match") and old_id in found
    assert "how it ended" in found and "Let's go with 5:35 per km" in found
    listed = past(current)
    assert listed.startswith("13 earlier conversations; the newest 10:")
    assert old_id not in listed and history.short_id(current) not in listed
    read = past(current, id = f"[{old_id}]")
    assert read.count("] owner: ") == 2 and read.rstrip().endswith("you: 5:35 it is.")
    assert old_id not in past(old, query = "pace")
    assert past(current, query = "Iceland trip").startswith("No earlier conversation")
    assert is_always_safe_tool("search_past_conversations")
