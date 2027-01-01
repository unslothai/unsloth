# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import json
import os
import stat
import sqlite3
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
    fit,
    history,
    jobs,
    memory_view,
    prompt,
    store,
    tools,
    workspace,
)
from core.claw import files as claw_files
from core.claw.approvals import claw_confirmation_rule
from core.inference import file_history
from core.inference import tools as studio_tools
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
def _claw(
    ws,
    kind = "chat",
    **fields,
):
    fields.setdefault("full_access", False)
    context = tools.ClawContext(kind, str(ws), timezone = BERLIN, **fields)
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


def _part(result = None, **call):
    part = {"type": "tool-call", "toolCallId": "c", "toolName": "python", "argsText": "{}", **call}
    return part if result is None else {**part, "result": result}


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
            "metadata": metadata[0] if metadata else None,
            "createdAt": created + 60_000 * n,
        }
        for n, (role, content, *metadata) in enumerate(rows)
    ]
    studio_db.sync_chat_messages(thread, messages, return_rows = False)
    return thread


def _talk(*texts, day = 0):
    """An agent conversation in which the owner and the agent say ``texts`` in turn."""
    rows = [(("user", "assistant")[n % 2], text) for n, text in enumerate(texts)]
    created = 1793750400000 + day * 24 * jobs.HOUR_MS
    return _thread(rows, createdAt = created, projectId = workspace.ensure_project()["id"])


@pytest.fixture()
def edit(ws, monkeypatch):
    monkeypatch.setattr(studio_tools, "_get_workdir", lambda *_: str(ws))

    def edit_file(path, *pairs):
        edits = [{"old_string": old, "new_string": new} for old, new in pairs]
        call = {"path": str(path), "edits": edits}
        return studio_tools.execute_tool("edit_file", call, session_id = "agent")

    return edit_file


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
    first = [_tg(7, 1, 10, "hi")["id"]]
    assert _tg(7, 1, 10, "hi") is None and _queued(7, 1) == ["hi"]
    store.mark_inbound(first, "running")
    assert _queued(7, 1) == []
    assert store.requeue_running() == 1 and _queued(7, 1) == ["hi"]
    store.mark_inbound(first, "running")
    store.record_answer(first, [_entry(html = "hello")])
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
    name = "morning-news"
    _manage("create", title = "Morning News", when = "daily 09:00", prompt = "Send the news.")
    job = store.get_job(name)
    assert job["schedule"] == {"kind": "daily", "time": "09:00"}
    assert job["nextRunAt"] > store.now_ms()
    assert "Error" in _manage("add", name = "morning news", schedule = "daily 10:00", goal = "x")
    _manage("update", name = name, focus = "AI news only", notify = "always")
    assert workspace.read_job_goal(name) == ("Send the news.", "AI news only")
    assert store.get_job(name)["deliver"] == "always"
    for action, enabled in (("disable", False), ("enable", True)):
        _manage(action, name = name)
        assert bool(store.get_job(name)["enabled"]) is enabled
    _manage("run_now", name = name)
    assert [run["source"] for run in store.queued_runs()] == ["manual"]
    assert "- **morning-news** · daily 09:00" in _manage("list")
    _manage("remove", name = name)
    assert store.get_job(name) is None and _manage("list") == "No jobs yet."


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


@pytest.mark.parametrize("kind", ["chat", "job", "heartbeat"])
def test_claw_tools_are_offered_by_kind_and_only_inside_a_claw_request(ws, kind):
    assert tools.offered() is None and tools.execute("job", {"action": "list"}) is None
    chat_only, run_only = {"job", "search_past_conversations"}, {"job_done"}
    present, absent = (chat_only, run_only) if kind == "chat" else (run_only, chat_only)
    with _claw(ws, kind, job_slug = "s"):
        names = {tool["function"]["name"] for tool in tools.offered()}
        assert present | {"send_file"} <= names and not absent & names
        assert all("not available" in tools.execute(n, {"action": "list"}) for n in absent)


def test_send_file_containment_and_flat_image_guard(ws, tmp_path):
    outside, good = tmp_path / "secret.txt", ws / "out" / "good.png"
    outside.write_text("TOKEN")
    (ws / "link.txt").symlink_to(outside)
    Image.effect_noise((64, 64), 90).save(good)
    Image.new("RGB", (64, 64), (255, 0, 0)).save(ws / "out" / "red.png")
    with _claw(ws) as context:
        assert _send("out/good.png", caption = "a plot").startswith("Queued out/good.png (photo")
        [queued] = context.files
        assert queued["caption"] == "a plot"
        assert "Already queued" in tools.execute("send_file", {"file": "out/good.png"})
        refused = _send("out/red.png")
        assert refused.startswith("Not sent") and "#ff0000" in refused
        assert _send("out/red.png").startswith("Queued")
        for path in (outside, "../secret.txt", "link.txt"):
            assert "outside the workspace" in _send(path)
        missing = _send("out/nope.png")
        assert "does not exist" in missing and "out/good.png" in missing
        staged, checked = Path(queued["path"]), good.read_bytes()
        good.unlink()
        good.symlink_to(outside)
        assert ws.resolve() not in staged.resolve().parents and staged.read_bytes() == checked
    first, second = ["secret.txt"], ["secret-1.txt", "secret.txt"]
    for text, kept in (("TOKEN", first), ("TOKEN", first), ("NEW", second)):
        outside.write_text(text)
        with _claw(ws, full_access = True) as context:
            assert _send(outside).startswith("Queued")
        assert Path(context.files[0]["path"]).read_text() == text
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
    soul, heartbeat = ws / "SOUL.md", ws / workspace.HEARTBEAT_FILE
    for path, target in ((soul, secret), (heartbeat, elsewhere)):
        path.unlink()
        path.symlink_to(target)
    assert "TOKEN-123" not in prompt.system_prompt("chat", "sandbox", "UTC", str(ws))[0]
    workspace.heartbeat_add("Check the cluster")
    assert not elsewhere.exists() and "cluster" in heartbeat.read_text()


def test_uploads_never_replace_workspace_files(ws):
    inbox = ws / "inbox" / "d"
    inbox.mkdir(parents = True)
    before = {"report.pdf.txt": "the owner's notes", "report.pdf": "an older upload"}
    for name, text in before.items():
        (inbox / name).write_text(text)
    with fitz.open() as document:
        document.new_page().insert_text((72, 72), "quarterly numbers")
        saved = workspace.write_new_file("inbox/d/report.pdf", document.tobytes())
    assert saved == "inbox/d/report-1.pdf"
    info = claw_files.describe_file(saved, (ws / saved).read_bytes(), "application/pdf")
    assert {name: (inbox / name).read_text() for name in before} == before
    assert "Its text is in inbox/d/report-1.pdf.txt" in info["note"]
    assert "quarterly numbers" in (inbox / "report-1.pdf.txt").read_text()


@pytest.mark.parametrize("nofollow", [True, False])
def test_workspace_reads_and_writes_do_not_follow_links(ws, tmp_path, monkeypatch, nofollow):
    outside, pics = tmp_path / "outside", ws / "pics"
    outside.mkdir()
    pics.mkdir()
    secret = outside / "secret.png"
    secret.write_bytes(b"\x89PNG private")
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
    with _claw(ws, "job", job_slug = "watch") as context:
        assert "message is required" in tools.execute("job_done", {"notify": True})
        done = {"notify": "false", "message": "", "state": "Checked up to 1e9."}
        assert tools.execute("job_done", done).startswith("Recorded")
        assert context.job_done == {**done, "notify": False}
        assert workspace.read_job_state("watch") == "Checked up to 1e9."
        assert "already called" in tools.execute("job_done", {"notify": True, "message": "x"})
    workspace.write_job_state("watch", "second")
    previous = workspace.job_dir("watch") / "STATE.prev.md"
    assert previous.read_text().strip() == "Checked up to 1e9."


def test_history_messages_merge_owner_turns_and_replay_tools_verbatim():
    code = "print('x')\n" * 400
    asked = [
        ("user", text, {"claw": {"prefix": prefix, "modelText": text}})
        for prefix, text in (("[P1]", "hello"), ("[P2]", "again"))
    ]
    parts = [
        _part("y" * 5000, args = {"code": code}, argsText = "{bad json"),
        _part({"text": "a b", "images": []}, argsText = '{"command": "ls"}'),
        _part(argsText = "not json at all"),
    ]
    thread = _thread([*asked, ("assistant", [*parts, *_say("done")])])
    messages = prompt.history_messages(thread)
    owner, calls, *results, answer = messages
    assert owner == {"role": "user", "content": "[P1]\nhello\n\n[P2]\nagain"}
    sent = [json.loads(call["function"]["arguments"]) for call in calls["tool_calls"]]
    assert sent == [{"code": code}, {"command": "ls"}, {}]
    tool = {"role": "tool", "tool_call_id": "c", "name": "python"}
    assert results == [{**tool, "content": text} for text in ("y" * 5000, "a b", "(no output)")]
    assert answer == {"role": "assistant", "content": "done"}
    assert prompt.has_tool_history(messages)
    assert prompt.history_messages(thread, with_tools = False) == [owner, answer]


def test_tool_rounds_stay_apart_and_keep_their_provider_data():
    signature = {"google": {"thought_signature": "sig-1"}}
    parts = [
        _part(
            "ok",
            toolCallId = call_id,
            extra_content = signature,
            provenance = {"source": "local", "round_id": round_id},
        )
        for call_id, round_id in (("a", 0), ("b", 0), ("c", 1))
    ]
    metadata = {"openaiResponsesReasoning": {"byToolCall": {"a": ["ra"], "c": ["rc"]}}}
    replay = prompt._assistant_messages([*parts, *_say("Done.")], [0], metadata)
    assert [m["role"][0] for m in replay] == list("attata")
    rounds = [m for m in replay if m.get("tool_calls")]
    assert [[c["id"] for c in m["tool_calls"]] for m in rounds] == [["a", "b"], ["c"]]
    assert all(c["extra_content"] == signature for m in rounds for c in m["tool_calls"])
    assert [m["extra_content"]["openai_responses_reasoning"] for m in rounds] == [["ra"], ["rc"]]


def test_a_long_memory_file_keeps_its_newest_lines_and_says_what_is_hidden(ws):
    lines = "\n".join(f"- fact {i} " + "x" * 40 for i in range(400))
    (ws / "MEMORY.md").write_text("# Memory\n" + lines)
    shown = dict(workspace.persona_sections(True))["MEMORY.md"]
    assert "- fact 0 " in shown and "- fact 399 " in shown and "- fact 200 " not in shown
    assert "its middle is not shown" in shown
    assert len(shown.encode()) < workspace.MEMORY_CAP + 300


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
    waiting = store.request_run(job["id"])
    threads.append(_thread([], archived = True))
    store.start_run(waiting["id"], threads[-1])
    store.retry_run(waiting["id"], store.now_ms() + 60_000, "timeout", None)
    store.delete_job(job["id"])
    assert all(studio_db.get_chat_thread(t) is None for t in threads)


def test_past_conversations_find_an_old_decision(ws):
    def past(thread, **args):
        with _claw(ws, thread_id = thread):
            return tools.execute("search_past_conversations", args)

    old = _talk(
        "I signed up for the half marathon. What target pace is realistic?",
        "With a 52:00 10k, about 5:10 per km is a solid half marathon target.",
        "Let's go with 5:35 per km then, a finish around 1:58.",
        "5:35 it is.",
    )
    for n in range(12):
        _talk(f"Pasta idea {n}?", day = n + 1)
    current = _talk("half marathon pace?", day = 20)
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
    assert studio_tools.is_always_safe_tool("search_past_conversations")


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


@pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason = "this Python cannot load sqlite-vec",
)
def test_a_search_of_a_new_conversation_goes_on_in_the_earlier_ones(ws):
    filler = "The weather was fine and we walked along the coast for hours. " * 20
    _talk(f"My train was late. {filler}The train to Utrecht leaves from platform 11b. {filler}")
    new = _talk("Hello", day = 1)

    def search(query):
        return studio_tools.execute_tool("search_conversation", {"query": query}, thread_id = new)

    with _claw(ws, thread_id = new):
        found = search("From which platform does my train to Utrecht go?")
        assert found.startswith("Nothing in this conversation.") and "platform 11b" in found
        assert len(found) < len(filler)
        assert "No earlier conversation mentions" in search("zeppelin")
    assert "11b" not in search("train Utrecht platform")


def test_a_memory_edit_in_the_wrong_folder_lands_in_the_memory(ws, edit, tmp_path):
    memory = ws / "MEMORY.md"
    memory.write_text("# Memory\n")
    (ws / "shop").mkdir()
    with _claw(ws):
        edit("out/MEMORY.md", ("# Memory\n", "# Memory\n- Boat: Marigold\n"))
        edit(tmp_path / "not" / "MEMORY.md", ("- Boat: Marigold\n", "- Boat: Iris\n"))
        assert memory.read_text() == "# Memory\n- Boat: Iris\n"
        # The owner's own project files, and any other file, stay where they were asked for.
        for path in ("shop/MEMORY.md", "out/AGENTS.md"):
            edit(path, ("", "a draft\n"))
            assert (ws / path).read_text() == "a draft\n"
    assert memory.read_text() == "# Memory\n- Boat: Iris\n"
    assert not (ws / "out" / "MEMORY.md").exists()


def test_a_memory_file_with_windows_line_ends_reads_and_edits_like_any_other(ws, edit):
    (ws / "MEMORY.md").write_bytes(b"# Memory\r\n- Boat: Marigold\r\n- Car: green\r\n")
    assert workspace.shown_files()["MEMORY.md"] == "# Memory\n- Boat: Marigold\n- Car: green\n"
    with _claw(ws):
        edit("USER.md", ("- Boat: Marigold\n- Car: green", "- Boat: Iris\n- Car: green"))
    assert (ws / "MEMORY.md").read_bytes() == b"# Memory\r\n- Boat: Iris\r\n- Car: green\r\n"


def test_an_edit_of_the_wrong_memory_file_lands_where_the_text_is(ws, edit):
    old, new = "Address: Tulpstraat 14", "Address: Kanaalweg 82"
    user, soul, memory = (ws / name for name in ("USER.md", "SOUL.md", "MEMORY.md"))
    user.write_text(f"# User\n- {old}\n")
    soul.write_text("# Soul\n- Short\n")
    (ws / "notes.txt").write_text("nothing\n")
    with _claw(ws):
        assert edit("SOUL.md", (old, new)).startswith("Edited ./USER.md")
        assert user.read_text() == f"# User\n- {new}\n"
        memory.write_text(f"# M\n- {new}\n")
        # Text no file holds, no text, and text two files hold.
        for missing in (old, "", new):
            assert "SOUL.md says now:\n# Soul\n- Short" in edit("SOUL.md", (missing, "x"))
        shown = edit("notes.txt", (new, ""))
        assert shown.startswith("Error: ") and "says now" not in shown
    assert soul.read_text() == "# Soul\n- Short\n"
    assert new in user.read_text() and new in memory.read_text()


def test_a_memory_edit_does_not_write_a_line_a_second_time(ws, edit):
    text = "# Memory\n\n## Inbox\n- Boat: Marigold\n- Code: 7719\n"

    def after(name, *pairs):
        (ws / name).write_text(text)
        with _claw(ws):
            result = edit(name, *pairs)
        return (ws / name).read_text(), result

    again = ("## Inbox", "## Inbox\n- Boat: Marigold\n- Code: 7719\n- Bike: Gazelle")
    added = text.replace("## Inbox", "## Inbox\n- Bike: Gazelle")
    assert after("MEMORY.md", again)[0] == added
    assert after("notes.md", again)[0].count("Marigold") == 2
    # What the edit itself replaces is not a second copy.
    pin = ("- Code: 7719", "- Code: 7719\n- Pin: 1")
    assert after("MEMORY.md", pin)[0] == text + "- Pin: 1\n"
    shorter = ("- Boat: Marigold\n- Code: 7719", "- Code: 7719")
    assert after("MEMORY.md", shorter)[0].count("Code") == 1
    nothing_new = ("## Inbox", "## Inbox\n- Code: 7719")
    assert "8824" in after("MEMORY.md", nothing_new, ("- Code: 7719", "- Code: 8824"))[0]
    unchanged, result = after("MEMORY.md", nothing_new)
    assert unchanged == text and result.startswith("Error: ")


def test_a_corrected_fact_is_put_back_only_when_that_is_meant(ws, edit):
    memory = ws / "MEMORY.md"
    memory.write_text("# Memory\n\n## Inbox\n- Kitchen budget: 4200 euros\n- Key: Yusuf\n")

    def turn(
        said,
        *edits,
        kind = "chat",
    ):
        with _claw(ws, kind, said = said):
            return [edit("MEMORY.md", pair) for pair in edits][-1]

    def edited(said, *edits):
        assert turn(said, *edits).startswith("Edited ")

    b4200, b5100, b4750 = (f"- Kitchen budget: {n} euros" for n in (4200, 5100, 4750))
    edited("The budget is 5100 euros now.", (b4200, b5100))
    edited("We have 4750 euros for it.", (b5100, b4750))
    for old in (b4200, b5100):
        refused = turn("What is the budget for the kitchen?", (b4750, old))
        assert refused.startswith("Error: nothing was changed.") and b4750 in refused
    assert b4750 in memory.read_text()
    # Written in other words it is the same old value.
    street = "- Home: Tulpstraat 14"
    edited("Home is Tulpstraat 14, Delft.", ("- Key: Yusuf", f"- Key: Yusuf\n{street}, Delft"))
    edited("I moved to Kade 8.", (f"{street}, Delft", "- Home: Kade 8"))
    assert "is an old value" in turn("Where do I live?", ("- Home: Kade 8", f"{street} in Delft"))
    # What was replaced is not kept: the owner may have asked to forget it.
    assert "4200" not in json.dumps(store.get_state(workspace.REPLACED_KEY))

    edited("No, 5100 euros after all.", (b4750, b5100))
    assert "4750" in turn("How much is it?", (b5100, b4750))
    # The owner need not name the value to undo a change: the same edit again in that turn is meant.
    edited("Undo that.", (b5100, b4750), (b5100, b4750))
    assert b4750 in memory.read_text()
    # What a job watches may go back to an earlier value.
    assert turn("", (b4750, b5100), kind = "job").startswith("Edited ")
    # A line that was only lost can come back, and one turn may change its mind.
    edited("Tidy up.", ("- Key: Yusuf\n", ""))
    edited("Who has the key?", (b5100, f"{b5100}\n- Key: Yusuf"))
    yusuf, annelies = "Key: Yusuf", "Key: Annelies"
    edited("Annelies has the key.", (yusuf, annelies), (annelies, yusuf))


@pytest.mark.parametrize(
    "schedule, before, after",
    [
        ("every 2h between 09:00 and 17:00", "13:00", "14:00"),
        ("every 2h on thu", "14:00", "13:00"),
        ("0 */3 * * *", "15:00", "14:00"),
        ("daily 09:00", "09:00", "14:00"),
        ("every 2h", "14:07", "14:07"),
        ("*/30 * * * *", "12:30", "12:30"),
    ],
)
def test_a_new_time_zone_moves_what_is_read_off_the_clock(monkeypatch, schedule, before, after):
    # A Thursday, 12:07 in UTC and 07:07 in New York.
    now = int(datetime(2026, 12, 31, 12, 7, tzinfo = ZoneInfo("UTC")).timestamp() * 1000)
    monkeypatch.setattr(store, "now_ms", lambda: now)
    jobs.manage({"action": "add", "name": "news", "schedule": schedule, "goal": "x"}, "UTC")

    def due():
        return store.local_time(store.get_job("news")["nextRunAt"], "UTC").strftime("%H:%M")

    assert due() == before
    jobs.move_time_zone("America/New_York")
    assert due() == after and store.get_job("news")["timezone"] == "America/New_York"


def test_two_jobs_made_at_once_under_one_name_leave_the_first_whole(monkeypatch):
    both = threading.Barrier(2)

    def schedule(text, tz):
        # Both requests are past reading their arguments before either goes on.
        both.wait(5)
        return parse(text, tz)

    parse = jobs._schedule
    monkeypatch.setattr(jobs, "_schedule", schedule)

    def make(goal):
        try:
            return jobs.create("news", "daily 09:00", goal, "always", "UTC")["title"]
        except jobs.JobError as exc:
            return str(exc)

    with ThreadPoolExecutor(2) as pool:
        said = list(pool.map(make, ("Goal one.", "Goal two.")))
    title = store.get_job("news")["title"]
    assert workspace.read_job_goal("news")[0] == title and title in said
    assert sum("already exists" in text for text in said) == 1


def test_an_update_that_is_refused_leaves_the_goal():
    jobs.manage({"action": "add", "name": "news", "schedule": "daily 09:00", "goal": "Old."}, "UTC")
    change = {"action": "update", "name": "news", "goal": "New."}
    assert "Error" in jobs.manage({**change, "model": "no/such"}, "UTC", find_model = lambda _: None)
    assert workspace.read_job_goal("news")[0] == "Old." == store.get_job("news")["title"]
    jobs.manage(change, "UTC")
    assert workspace.read_job_goal("news")[0] == "New." == store.get_job("news")["title"]


def test_a_state_that_cannot_be_saved_leaves_the_one_that_is_there(ws, monkeypatch):
    jobs.manage({"action": "add", "name": "news", "schedule": "daily 09:00", "goal": "x"}, "UTC")
    workspace.write_job_state("news", "first")
    context = tools.ClawContext("job", str(ws), False, "UTC", job_slug = "news")

    def full(path, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(workspace, "_write_private", full)
    token = tools.activate(context)
    try:
        done = {"notify": True, "message": "Done.", "state": "second"}
        assert "could not be saved" in tools.execute("job_done", done)
    finally:
        tools.deactivate(token)
    assert workspace.read_job_state("news") == "first" and context.job_done["message"] == "Done."


@pytest.mark.parametrize("late", ["before", "after"])
def test_a_deleted_job_leaves_no_state_to_the_next_one_of_its_name(late):
    args = {"action": "add", "name": "news", "schedule": "daily 09:00", "goal": "x"}
    jobs.manage(args, "UTC")
    old = store.get_job("news")
    workspace.write_job_state("news", "old state")
    jobs.manage({"action": "delete", "name": "news"}, "UTC")
    if late == "before":
        jobs.save_state(old, "late state")
        jobs.log_run(old, "late line")
        assert not (workspace.home() / "jobs" / "news").exists()
        # Left by a crash, or by a version that still wrote it.
        workspace.write_job_state("news", "left state")
    jobs.manage(args, "UTC")
    if late == "after":
        jobs.save_state(old, "late state")
    assert workspace.read_job_state("news") == "" and workspace.read_job_goal("news")[0] == "x"
    jobs.save_state(store.get_job("news"), "new state")
    assert workspace.read_job_state("news") == "new state"


def test_the_files_a_job_makes_are_listed(ws):
    made = ("jobs/digest/report.csv", "jobs/digest/plots/STATE.md", "out/a.png", "notes.md")
    hidden = (
        "jobs/digest/GOAL.md",
        "jobs/digest/FOCUS.md",
        "jobs/digest/STATE.md",
        "jobs/digest/run.log",
        "inbox/a.png",
    )
    for name in (*made, *hidden, "MEMORY.md"):
        (ws / name).parent.mkdir(parents = True, exist_ok = True)
        (ws / name).write_text("x")
    listed = [name for name in (*made, *hidden, "MEMORY.md") if workspace.made_by_agent(name)]
    assert listed == list(made)


def test_two_jobs_deleted_in_one_second_are_both_thrown_away_for_good(monkeypatch):
    trash = workspace.home() / "jobs" / ".trash"
    for goal in ("one", "two"):
        workspace.write_job_goal("news", goal)
        workspace.remove_job_files("news")
    assert len(list(trash.iterdir())) == 2 and not (workspace.home() / "jobs" / "news").exists()
    delivery.prune_trash()
    assert len(list(trash.iterdir())) == 2
    monkeypatch.setattr(delivery, "FINISHED_KEEP_S", -60)
    delivery.prune_trash()
    assert list(trash.iterdir()) == []


def test_a_goal_with_a_focus_heading_of_its_own_stays_whole():
    goal = "# Train\n\n## Focus\nUse seed 7.\n\n## Data\nNever upload it."
    workspace.write_job_goal("train", goal)
    assert workspace.read_job_goal("train") == (goal, "")
    for focus in ("the loss", "first\n## Focus\nsecond", ""):
        workspace.set_job_focus("train", focus)
        assert workspace.read_job_goal("train") == (goal, focus.replace("## F", "### F"))


@pytest.mark.parametrize("window, most", [(4096, 9_000), (131072, 30_000)])
def test_no_part_of_a_brief_outgrows_the_window(ws, window, most):
    long = "\n".join(f"- line {n} of it" for n in range(8000))
    job = store.create_job("news", "News", HALF_HOURLY, "UTC", "always", None)
    workspace.write_job_goal("news", "Goal.", long)
    workspace.write_job_state("news", long)
    shown = jobs.run_user_message(job, store.now_ms(), None, None, window)
    assert len(shown) < most and "Read jobs/news/FOCUS.md for the rest." in shown
    assert (ws / "jobs" / "news" / "FOCUS.md").read_text() == long
    tasks = [f"check {n}" for n in range(8000)]
    workspace.write_job_state(jobs.HEARTBEAT_SLUG, long)
    beat = jobs.heartbeat_user_message(tasks, store.now_ms(), "UTC", long, window)
    assert len(beat) < most and "Read HEARTBEAT.md for the rest." in beat


def test_a_discarded_retry_takes_its_conversation_along():
    job = store.create_job("news", "News", HALF_HOURLY, "UTC", "always", None)
    run, thread = store.request_run(job["id"]), _thread([], archived = True)
    store.start_run(run["id"], thread)
    store.retry_run(run["id"], store.now_ms(), "timeout", None)
    store.delete_run(run["id"])
    assert store.recent_runs(job["id"]) == [] and studio_db.get_chat_thread(thread) is None


PEOPLE = "# People\n\n## Alice\n- Lives in Berlin.\n\n## Bob\n- Lives in Oslo.\n"


LONG = "- Notes: " + "word " * 80


@pytest.mark.parametrize(
    "changed, note",
    [
        # None: the files are shown anew, a note would not tell it.
        (PEOPLE.replace("Berlin", "x").replace("Oslo", "Berlin").replace("x", "Oslo"), None),
        (PEOPLE + "- Lives in Berlin.\n", None),
        (PEOPLE.replace("- Lives in Oslo.", "\n## Eve\n- Lives in Oslo."), None),
        (PEOPLE.replace("## Bob", "## Eve"), None),
        (PEOPLE.replace("Oslo.", "Oslo.\n" + LONG + "changed"), None),
        (PEOPLE.replace("\n\n", "\n\n\n"), ""),
        (PEOPLE + "- Uses Linux.\n", "Now in MEMORY.md:\n# People\n## Bob\n- Uses Linux."),
        (
            PEOPLE.replace("Berlin.", "Berlin.\n- Uses Linux."),
            "Now in MEMORY.md:\n# People\n## Alice\n- Uses Linux.",
        ),
        (
            PEOPLE.replace("Berlin", "Rome") + "- Uses Linux.\n\n## Eve\n- Likes tea.\n",
            "No longer in MEMORY.md:\n# People\n## Alice\n- Lives in Berlin.\n"
            "Now in MEMORY.md:\n# People\n## Alice\n- Lives in Rome.\n"
            "## Bob\n- Uses Linux.\n## Eve\n- Likes tea.",
        ),
    ],
)
def test_a_changed_memory_says_whom_a_fact_is_about(changed, note):
    workspace._write("MEMORY.md", PEOPLE)
    assert memory_view.update("t", 65536)[0]["MEMORY.md"] == PEOPLE
    workspace._write("MEMORY.md", changed)
    files, told = memory_view.update("t", 65536)
    assert files["MEMORY.md"] == (changed if note is None else PEOPLE)
    assert (note in told) if note else told == ""
    assert memory_view.update("t", 65536) == (files, "")


@pytest.mark.parametrize(
    "old, new, kept",
    [
        # Of another person.
        (
            "- Lives in Oslo.",
            "- Lives in Berlin.\n- Likes tea.",
            "- Lives in Berlin.\n- Likes tea.",
        ),
        ("- Likes jazz.", "- Likes jazz.\n\n## Eve\n- Likes jazz.", None),
        # The line above or below, sent along.
        ("- Likes jazz.", "- Lives in Oslo.\n- Likes rock.", "- Likes rock."),
        ("- Lives in Oslo.", "- Lives in Rome.\n- Likes jazz.", "- Lives in Rome."),
    ],
)
def test_only_lines_of_the_same_part_are_repeats(old, new, kept):
    workspace._write("MEMORY.md", PEOPLE + "- Likes jazz.\n")
    edits = [
        {"old_string": old, "new_string": new},
        {"old_string": "# People", "new_string": "# Us"},
    ]
    (edit, _) = workspace.without_repeats("MEMORY.md", edits)
    assert edit["new_string"] == (kept or new)


def test_a_task_added_while_another_is_ticked_off_stays(monkeypatch):
    workspace.seed_templates()
    workspace.heartbeat_add("old task")
    write, both = workspace._write, threading.Barrier(2)

    def slow(name, text):
        # Both have read the list by now, if nothing keeps them apart.
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait(0.5)
        write(name, text)

    monkeypatch.setattr(workspace, "_write", slow)
    with ThreadPoolExecutor(2) as pool:
        said = [pool.submit(workspace.heartbeat_add, "new task")]
        said.append(pool.submit(workspace.heartbeat_done, "old task"))
        assert not [one for one in said if one.result().startswith("Error")]
    assert workspace.heartbeat_tasks() == ["new task"]


def _attached(*names, size = 10 * 1024):
    found = [claw_files.describe_file(name, b"word " * (size // 5), "text/plain") for name in names]
    text = "\n\n".join(["Summarize these.", *(file["note"] for file in found)])
    return ("user", "Summarize these.", {"claw": {"modelText": text, "files": found}})


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("window, inlined", [(8192, 0), (32768, 2), (None, 10)])
def test_attached_texts_fit_the_window_together(window, inlined, separate):
    names = [f"inbox/{n}.txt" for n in range(10)]
    rows = [_attached(name) for name in names] if separate else [_attached(*names)]
    thread = _thread([*rows, ("assistant", "Done."), _attached("inbox/small.txt", size = 500)])
    asked, _, later = prompt.history_messages(thread, window = window)
    assert asked["content"].count("<attachment ") == inlined
    assert all(name in asked["content"] for name in names)
    assert asked["content"].count("does not fit here") == 10 - inlined
    assert "<attachment " in later["content"] and "does not fit" not in later["content"]
    if window:
        assert fit.tokens(asked["content"]) < fit.room(window) * 0.45


def test_a_memory_note_repeats_a_heading_that_two_people_have():
    part = "## {}\n### Home\n- {}\n"
    before = {"MEMORY.md": part.format("Alice", "Berlin") + part.format("Bob", "Oslo")}
    after = {"MEMORY.md": part.format("Alice", "Rome") + part.format("Bob", "Bern")}
    _, now = memory_view._changes(before, after).split("Now in MEMORY.md:\n")
    assert now == "## Alice\n### Home\n- Rome\n## Bob\n### Home\n- Bern"


@pytest.mark.parametrize("full_access", [True, False])
@pytest.mark.parametrize("how", ["named", "linked", "listed"])
def test_send_file_never_sends_studios_own_credentials(ws, full_access, how):
    from utils.paths.storage_roots import studio_root

    token = claw_config.save_token("123:abc")
    password = studio_root() / "auth" / ".bootstrap_password"
    password.parent.mkdir(parents = True, exist_ok = True)
    password.write_text("secret words")
    (ws / "notes.txt").write_text("fine")
    context = tools.ClawContext("chat", str(ws), full_access, "UTC")
    active = tools.activate(context)
    try:
        for secret in (token, password):
            path = str(secret)
            if how == "linked":
                (ws / f"link-{secret.name}").symlink_to(secret)
                path = f"link-{secret.name}"
            said = tools.execute("send_file", {"path": [path] if how == "listed" else path})
            assert ("Blocked for safety" in said) if full_access else ("Error" in said)
            assert "secret words" not in said and "123:abc" not in said
        assert context.files == [] and list((ws / "out").iterdir()) == []
        assert not list((claw_config.claw_home() / tools.SENT_DIR).glob("*"))
        assert tools.execute("send_file", {"path": "notes.txt"}).startswith("Queued")
    finally:
        tools.deactivate(active)


@pytest.mark.parametrize("mode, asked", [("risky", True), ("all", True), ("never", False)])
def test_sending_a_private_file_asks_first(ws, tmp_path, mode, asked):
    key, photo = tmp_path / ".ssh" / "id_rsa", tmp_path / "photo.png"
    for file in (key, photo, ws / ".env"):
        file.parent.mkdir(exist_ok = True)
        file.write_text("x")
    (ws / "link").symlink_to(key)
    rule = claw_confirmation_rule(mode, True, str(ws))
    for path in (str(key), "link", [str(photo), str(key)]):
        assert bool(rule("send_file", {"path": path})) == asked
    for path in (str(photo), ".env"):
        assert not rule("send_file", {"path": path})


@pytest.mark.parametrize("edited", ["before the note", "the noted message", "after the note", None])
def test_an_edit_that_drops_a_memory_note_shows_the_files_anew(edited):
    workspace._write("MEMORY.md", "- Lives in London.\n")
    thread = _thread([("user", "q0"), ("assistant", "a0"), ("user", "q1"), ("assistant", "a1")])
    assert "London" in memory_view.update(thread, 65536, f"{thread}-0")[0]["MEMORY.md"]
    workspace._write("MEMORY.md", "- Lives in Paris.\n")
    files, note = memory_view.update(thread, 65536, f"{thread}-2")
    assert "London" in files["MEMORY.md"] and "Paris" in note
    parents = {"before the note": None, "the noted message": 1, "after the note": 3, None: 3}
    parent = parents[edited]
    message = {
        "id": f"{thread}-new",
        "threadId": thread,
        "parentId": None if parent is None else f"{thread}-{parent}",
        "role": "user",
        "content": _say("changed"),
        "createdAt": 10_000_000,
    }
    studio_db.sync_chat_messages(thread, [message], return_rows = False)
    files, note = memory_view.update(thread, 65536, message["id"])
    dropped = edited in ("before the note", "the noted message")
    assert ("Paris" in files["MEMORY.md"]) == dropped and note == ""
