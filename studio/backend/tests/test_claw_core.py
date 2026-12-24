# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import stat
import threading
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
    store,
    tools,
    workspace,
)
from core.claw import files as claw_files
from core.inference import file_history
from core.inference.tools import is_always_safe_tool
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
        assert os.name == "nt" or stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert claw_config.is_paired(claw_config.load_config())
    assert claw_config.load_token() == "123:abc"
    assert claw_config.redact("url bot123:abc/getMe", "123:abc") == "url bot<token>/getMe"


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
    assert "TOKEN-123" not in prompt.system_prompt("chat", "sandbox", "UTC", str(ws))[0]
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
        monkeypatch.delattr(os, "O_NOFOLLOW", raising = False)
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


def test_a_viewed_image_is_replayed_as_an_image_and_never_as_text():
    from core.inference import mcp_images

    buffer = io.BytesIO()
    Image.effect_noise((64, 64), 90).save(buffer, "PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    marked = "\n__MCP_IMAGES__:" + json.dumps([{"data": data, "mimeType": "image/png"}])
    call = {"type": "tool-call", "toolCallId": "c", "toolName": "view_image", "argsText": "{}"}
    thread = _thread(
        [
            ("user", "look", None),
            ("assistant", [{**call, "result": "cat.png" + marked}, *_say("A cat.")], None),
            ("user", "again", None),
        ]
    )
    history_sent = prompt.history_messages(thread)
    assert history_sent[2]["content"] == "cat.png" + marked
    assert prompt.history_messages(thread) == history_sent
    promoted: list = []
    seeing = mcp_images.promote_history(history_sent, vision = True, promoted_out = promoted)
    blind = mcp_images.promote_history(history_sent, vision = False)
    assert len(promoted) == 1 and seeing[2]["content"] == blind[2]["content"] == "cat.png"
    assert data[:40] not in json.dumps(blind)
    texts = [
        p.get("text", "") for m in seeing if isinstance(m["content"], list) for p in m["content"]
    ]
    assert texts and not any(data[:40] in text for text in texts)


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


def test_reports_queued_at_once_are_all_kept(monkeypatch):
    read, all_read = store.get_state, threading.Barrier(3)

    def read_together(*args):
        items = read(*args)
        # Unlocked callers all meet here holding the same list; locked ones time out alone.
        with contextlib.suppress(threading.BrokenBarrierError):
            all_read.wait(0.3)
        return items

    store.set_state(conversation.DELIVERIES_KEY, [{"id": "written"}])
    monkeypatch.setattr(store, "get_state", read_together)
    with ThreadPoolExecutor(3) as pool:
        for report in ("a", "b"):
            pool.submit(conversation.Conversation.queue_deliveries, [{"id": report}])
        pool.submit(conversation._drop_written, ["written"])
    kept = read(conversation.DELIVERIES_KEY)
    assert sorted(item["id"] for item in kept) == ["a", "b"]


def _in_past_chats(*texts, when = 1793750400000):
    """A finished agent conversation holding ``texts`` in turn, and a new one to ask from."""
    project = store.get_state(workspace.PROJECT_STATE_KEY)
    if not project:
        project = str(uuid.uuid4())
        base = {"id": project, "name": "Claw", "system": "claw", "createdAt": 1, "updatedAt": 1}
        fields = {"instructions": "", "mcpServerIds": None, "archived": False}
        studio_db.upsert_chat_project({**base, **fields})
        store.set_state(workspace.PROJECT_STATE_KEY, project)
    rows = [(("user", "assistant")[n % 2], text, None) for n, text in enumerate(texts)]
    _thread(rows, createdAt = when, projectId = project)
    return _thread([("user", "Hello", None)], createdAt = when + 1, projectId = project)


def test_a_search_of_a_new_conversation_goes_on_in_the_earlier_ones(ws):
    from core.inference.tools import execute_tool

    new = _in_past_chats("My train to Utrecht leaves from platform 11b.", "Noted.")
    asked = {"query": "train Utrecht platform"}
    with _claw(ws, thread_id = new):
        found = execute_tool("search_conversation", asked, thread_id = new)
        assert found.startswith("Nothing in this conversation.") and "platform 11b" in found
        nothing = execute_tool("search_conversation", {"query": "zeppelin"}, thread_id = new)
        assert "No earlier conversation mentions" in nothing
    assert "11b" not in execute_tool("search_conversation", asked, thread_id = new)


def test_a_long_message_is_shown_where_it_says_most_of_what_was_asked():
    filler = "The weather was fine and we walked along the coast for hours. " * 20
    text = f"My train was late. {filler}The train to Utrecht leaves from platform 11b. {filler}"
    shown = history._snippet(
        text, history._words("From which platform does my train to Utrecht go?")
    )
    assert "platform 11b" in shown and len(shown) <= history.SNIPPET_CHARS + 6


def test_the_best_conversation_gets_the_most_room():
    rows = [(str(n), n, "owner", f"boat item {n}", []) for n in range(9)]
    found = [{"id": f"c{n}", "created": n, "updated": n, "rows": rows} for n in range(7)]
    ranked, _ = history._rank(found, ["boat"])
    shown = [
        history._picked(c["rows"], matches, ["boat"], count)
        for (c, matches), count in zip(ranked, history.SEARCH_SNIPPETS)
    ]
    assert len(shown[0]) > len(shown[-1]) == 1


def test_a_past_correction_is_shown_beside_what_it_corrects(ws):
    new = _in_past_chats(
        "Remember that the code of my storage unit is 7719.",
        "The code of your storage unit is saved: 7719.",
        "What is the code of my storage unit?",
        "The code of your storage unit is 7719.",
        "Correction: the code of my storage unit is now 8824.",
        "Updated.",
        "What is the code of my storage unit?",
        "I will look it up.",
    )
    with _claw(ws, thread_id = new):
        found = tools.execute("search_past_conversations", {"query": "storage unit code"})
    assert "7719" in found and "now 8824" in found and "said later holds" in found


@pytest.mark.parametrize("old", ["## Inbox\n- Boat: Marigold\n- Plumber: 14 March", ""])
def test_an_edit_that_misses_a_memory_file_shows_what_it_says(ws, monkeypatch, old):
    from core.inference import tools as studio_tools

    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))
    (ws / workspace.MEMORY_FILE).write_text("# Memory\n\n## Inbox\n\n- Boat: Marigold\n")
    (ws / "notes.txt").write_text("something else\n")

    def edit(path):
        call = {"path": path, "edits": [{"old_string": old, "new_string": "- Code: 7719"}]}
        with _claw(ws):
            return studio_tools.execute_tool("edit_file", call, session_id = "agent")

    assert "MEMORY.md says now:\n# Memory\n\n## Inbox\n\n- Boat: Marigold" in edit("MEMORY.md")
    assert "says now" not in edit("notes.txt")


def test_a_memory_edit_in_the_wrong_folder_lands_in_the_memory(ws, monkeypatch, tmp_path):
    from core.inference import tools as studio_tools

    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))
    memory = ws / workspace.MEMORY_FILE
    memory.write_text("# Memory\n")
    (ws / "out").mkdir(exist_ok = True)
    (ws / "shop").mkdir()

    def edit(path, old, new):
        call = {"path": path, "edits": [{"old_string": old, "new_string": new}]}
        with _claw(ws):
            return studio_tools.execute_tool("edit_file", call, session_id = "agent")

    assert edit("out/MEMORY.md", "# Memory\n", "# Memory\n- Boat: Marigold\n").startswith("Edited ")
    gone = str(tmp_path / "not" / "there" / "MEMORY.md")
    assert edit(gone, "- Boat: Marigold\n", "- Boat: Iris\n").startswith("Edited ")
    assert memory.read_text() == "# Memory\n- Boat: Iris\n"
    # Files of a project the owner has, and any other file, stay where they were asked for.
    edit("shop/MEMORY.md", "", "for the shop\n")
    edit("out/AGENTS.md", "", "a draft\n")
    assert (ws / "shop" / "MEMORY.md").read_text() == "for the shop\n"
    assert (ws / "out" / "AGENTS.md").read_text() == "a draft\n"
    assert not (ws / "out" / "MEMORY.md").exists()


def test_an_edit_of_the_wrong_memory_file_lands_where_the_text_is(ws, monkeypatch):
    from core.inference import tools as studio_tools

    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))
    old, new = "Address: Tulpstraat 14", "Address: Kanaalweg 82"
    files = {"USER.md": f"# User\n- {old}\n", "SOUL.md": "# Soul\n- Short\n", "MEMORY.md": "# M\n"}
    for name, text in files.items():
        (ws / name).write_text(text)

    def edit(path, *pairs):
        edits = [{"old_string": a, "new_string": b} for a, b in pairs]
        with _claw(ws):
            call = {"path": path, "edits": edits}
            return studio_tools.execute_tool("edit_file", call, session_id = "agent")

    assert edit("SOUL.md", (old, new)).startswith("Edited ./USER.md")
    assert (ws / "USER.md").read_text() == f"# User\n- {new}\n"
    assert (ws / "SOUL.md").read_text() == files["SOUL.md"]
    # Text no file holds, text two files hold, and other files: as before.
    assert "SOUL.md says now" in edit("SOUL.md", (old, new))
    (ws / "MEMORY.md").write_text(f"# M\n- {new}\n")
    assert "SOUL.md says now" in edit("SOUL.md", (new, ""))
    (ws / "notes.txt").write_text("nothing\n")
    assert edit("notes.txt", (new, "")).startswith("Error: ")
    assert new in (ws / "USER.md").read_text() and new in (ws / "MEMORY.md").read_text()


def test_a_memory_edit_does_not_write_a_line_a_second_time(ws, monkeypatch):
    from core.inference import tools as studio_tools

    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))
    memory, notes = ws / workspace.MEMORY_FILE, ws / "notes.md"
    text = "# Memory\n\n## Inbox\n- Boat: Marigold\n- Code: 7719\n"

    def edit(path, *pairs):
        path.write_text(text)
        edits = [{"old_string": a, "new_string": b} for a, b in zip(pairs[::2], pairs[1::2])]
        call = {"path": path.name, "edits": edits}
        with _claw(ws):
            result = studio_tools.execute_tool("edit_file", call, session_id = "agent")
        return result, path.read_text()

    again = "## Inbox\n- Boat: Marigold\n- Code: 7719\n- Bike: Gazelle"
    assert edit(memory, "## Inbox", again)[1] == text.replace(
        "## Inbox", "## Inbox\n- Bike: Gazelle"
    )
    # What the edit replaces is not a second copy, and other files are the model's own.
    assert edit(memory, "- Code: 7719", "- Code: 7719\n- Pin: 1")[1] == text + "- Pin: 1\n"
    assert edit(memory, "- Boat: Marigold\n- Code: 7719", "- Code: 7719")[1].count("Code") == 1
    assert edit(notes, "## Inbox", again)[1].count("Marigold") == 2
    # Nothing new at all: said so, unless another edit of the same call has something.
    pair = ("## Inbox", "## Inbox\n- Code: 7719")
    assert "8824" in edit(memory, *pair, "- Code: 7719", "- Code: 8824")[1]
    result, after = edit(memory, "## Inbox", "## Inbox\n- Code: 7719")
    assert result.startswith("Error: ") and after == text


def test_a_corrected_fact_is_not_put_back_unless_the_owner_says_so(ws, monkeypatch):
    from core.inference import tools as studio_tools

    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))
    memory = ws / workspace.MEMORY_FILE
    memory.write_text("# Memory\n\n## Inbox\n- Kitchen budget: 4200 euros\n- Key: Yusuf\n")

    def turn(said, *edits):
        with _claw(ws) as context:
            context.said = said
            for old, new in edits:
                pair = [{"old_string": old, "new_string": new}]
                call = {"path": "MEMORY.md", "edits": pair}
                result = studio_tools.execute_tool("edit_file", call, session_id = "agent")
        return result

    b4200, b5100, b4750 = (f"- Kitchen budget: {n} euros" for n in (4200, 5100, 4750))
    assert turn("The budget is 5100 euros now.", (b4200, b5100)).startswith("Edited ")
    assert turn("We have 4750 euros for it.", (b5100, b4750)).startswith("Edited ")
    for old in (b4200, b5100):
        refused = turn("What is the budget for the kitchen?", (b4750, old))
        assert refused.startswith("Error: nothing was changed.") and b4750 in refused
    assert b4750 in memory.read_text()
    # Written in other words it is the same old value.
    street = "- Home: Tulpstraat 14"
    moved = (
        ("- Key: Yusuf", f"- Key: Yusuf\n{street}, Delft"),
        (f"{street}, Delft", "- Home: Kade 8"),
    )
    assert turn("Home is Tulpstraat 14, Delft.", moved[0]).startswith("Edited ")
    assert turn("I moved to Kade 8.", moved[1]).startswith("Edited ")
    assert "is an old value" in turn("Where do I live?", ("- Home: Kade 8", f"{street} in Delft"))
    # What was replaced is not kept: the owner may have asked to forget it.
    assert "4200" not in json.dumps(store.get_state(workspace.REPLACED_KEY))

    assert turn("No, 5100 euros after all.", (b4750, b5100)).startswith("Edited ")
    assert "4750" in turn("How much is it?", (b5100, b4750))
    # A line that was only lost can come back, and one turn may change its mind.
    assert turn("Tidy up.", ("- Key: Yusuf\n", "")).startswith("Edited ")
    assert turn("Who has the key?", (b5100, f"{b5100}\n- Key: Yusuf")).startswith("Edited ")
    first, second = ("Key: Yusuf", "Key: Annelies"), ("Key: Annelies", "Key: Yusuf")
    assert turn("Annelies has the key.", first, second).startswith("Edited ")
