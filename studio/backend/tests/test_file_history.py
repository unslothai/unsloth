# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import importlib.util
import itertools
import json
import os
import stat
import subprocess
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.inference import file_history, tools
from core.inference.tools import execute_tool


@pytest.fixture
def chat(tmp_path, monkeypatch):
    workdir = tmp_path / "sandbox"
    workdir.mkdir()
    history = file_history.FileHistory(str(tmp_path / "file_history"))
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    monkeypatch.setattr(file_history, "store", lambda: history)
    yield workdir, history
    file_history.set_turn(None, None)


def _walk(workdir):
    return tools._history_walk(workdir)


def _rewind(history, turn_ids, **kwargs):
    return history.rewind("chat-1", turn_ids, _walk, **kwargs)


def _edit(path, old, new):
    return execute_tool(
        "edit_file",
        {"path": path, "edits": [{"old_string": old, "new_string": new}]},
        session_id = "s",
    )


def _terminal(command):
    return execute_tool("terminal", {"command": command}, session_id = "s")


def test_edit_file_turns_rewind_in_order(chat):
    workdir, history = chat
    (workdir / "keep.txt").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("app.py", "", "x = 1\n")
    _edit("keep.txt", "original", "changed")
    file_history.set_turn("chat-1", "u2")
    _edit("app.py", "x = 1", "x = 2")

    report = _rewind(history, ["u2"])
    assert report.restored == ["app.py"]
    assert (workdir / "app.py").read_text(encoding = "utf-8") == "x = 1\n"
    assert (workdir / "keep.txt").read_text(encoding = "utf-8") == "changed\n"

    report = _rewind(history, ["u1", "u2"])
    assert report.deleted == ["app.py"] and report.restored == ["keep.txt"]
    assert not (workdir / "app.py").exists()
    assert (workdir / "keep.txt").read_text(encoding = "utf-8") == "original\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_terminal_and_python_writes_and_deletes_are_restored(chat):
    workdir, history = chat
    (workdir / "data.csv").write_text("a,b\n", encoding = "utf-8")
    (workdir / "old.txt").write_text("bye\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    # `rm` waits for approval in the terminal tool; python deletes without asking.
    _terminal("printf 'x' >> data.csv && printf hi > new.txt")
    execute_tool("python", {"code": "import os; os.remove('old.txt')"}, session_id = "s")
    assert (workdir / "data.csv").read_text(encoding = "utf-8") == "a,b\nx"

    report = _rewind(history, ["u1"])
    assert report.restored == ["data.csv"]
    assert report.deleted == ["new.txt"]
    assert report.recreated == ["old.txt"]
    assert (workdir / "data.csv").read_text(encoding = "utf-8") == "a,b\n"
    assert (workdir / "old.txt").read_text(encoding = "utf-8") == "bye\n"
    assert not (workdir / "new.txt").exists()


def test_a_dry_run_changes_nothing_and_a_second_rewind_is_a_no_op(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    preview = _rewind(history, ["u1"], dry_run = True)
    assert preview.has_changes and preview.deleted == ["a.txt"] and preview.undo_turn_id is None
    assert (workdir / "a.txt").exists()
    assert _rewind(history, ["u1"]).deleted == ["a.txt"]
    again = _rewind(history, ["u1"])
    assert again.has_changes and not (again.deleted or again.restored or again.recreated)


def test_a_file_changed_since_is_skipped_unless_forced(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "mine\n")
    (workdir / "notes.md").write_text("the user's own edit\n", encoding = "utf-8")
    report = _rewind(history, ["u1"])
    assert report.conflicts == ["notes.md"]
    assert (workdir / "notes.md").read_text(encoding = "utf-8") == "the user's own edit\n"
    assert _rewind(history, ["u1"], force = True).deleted == ["notes.md"]


def test_a_rewind_can_be_undone(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "one\n")
    file_history.set_turn("chat-1", "u2")
    _edit("a.txt", "one", "two")
    report = _rewind(history, ["u2"])
    assert (workdir / "a.txt").read_text(encoding = "utf-8") == "one\n"
    undo = _rewind(history, [report.undo_turn_id])
    assert undo.restored == ["a.txt"]
    assert (workdir / "a.txt").read_text(encoding = "utf-8") == "two\n"


def _same_time_write(path, data):
    before = path.stat()
    path.write_bytes(data)
    os.utime(path, ns = (before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_mtime_ns == before.st_mtime_ns and path.stat().st_size == before.st_size


def test_a_same_size_edit_within_one_file_time_step_is_seen(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "one\n")
    _same_time_write(workdir / "a.txt", b"two\n")
    assert _rewind(history, ["u1"]).conflicts == ["a.txt"]
    assert (workdir / "a.txt").read_text(encoding = "utf-8") == "two\n"


def test_only_a_freshly_written_file_is_read_again(chat, monkeypatch):
    workdir, history = chat
    root = os.path.realpath(workdir)
    (workdir / "new.txt").write_text("new\n", encoding = "utf-8")
    (workdir / "old.txt").write_text("old\n", encoding = "utf-8")
    past = (workdir / "old.txt").stat().st_mtime_ns - 2 * file_history.FRESH_NS
    os.utime(workdir / "old.txt", ns = (past, past))
    history._walk_sync(root, _walk)
    read = []
    capture = history._capture
    monkeypatch.setattr(
        history, "_capture", lambda wd, rel, *rest: read.append(rel) or capture(wd, rel, *rest)
    )
    assert history._walk_sync(root, _walk) == {}
    assert read == ["new.txt"]


def test_a_file_that_grew_during_the_first_scan_is_not_read_on_every_call(chat, monkeypatch):
    workdir, history = chat
    root = os.path.realpath(workdir)
    log = workdir / "build.log"
    log.write_text("one\n", encoding = "utf-8")
    walked = _walk(root)
    log.write_text("one\ntwo\n", encoding = "utf-8")
    past = log.stat().st_mtime_ns - 2 * file_history.FRESH_NS
    os.utime(log, ns = (past, past))
    history._sync(root, walked[0])
    assert history._walk_sync(root, _walk) == {}
    read = []
    capture = history._capture
    monkeypatch.setattr(
        history, "_capture", lambda wd, rel, *rest: read.append(rel) or capture(wd, rel, *rest)
    )
    assert history._walk_sync(root, _walk) == {}
    history._state.clear()
    assert history._walk_sync(root, _walk) == {}
    assert read == []


def test_nothing_is_recorded_outside_a_chat_turn(chat):
    workdir, history = chat
    _edit("a.txt", "", "a\n")
    assert history._db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0
    assert not _rewind(history, ["u1"]).has_changes


def test_another_chats_changes_are_never_touched(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("mine.txt", "", "1\n")
    file_history.set_turn("chat-2", "v1")
    _edit("theirs.txt", "", "2\n")
    assert _rewind(history, ["u1"]).deleted == ["mine.txt"]
    assert (workdir / "theirs.txt").read_text(encoding = "utf-8") == "2\n"


def test_a_rewind_waits_for_a_running_call(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    token = history.begin("chat-1", str(workdir), "u2", _walk(str(workdir))[0])
    with pytest.raises(file_history.RewindBusy):
        _rewind(history, ["u1"])
    history.end(token, _walk(str(workdir))[0])
    assert _rewind(history, ["u1"]).deleted == ["a.txt"]


def test_deleting_the_chat_drops_its_history(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "first version\n")
    _edit("a.txt", "first version", "second version")
    stored = history._db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0]
    history.delete_chat("chat-1")
    assert history._db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0
    # Only the folder's current image is still referenced.
    assert history._db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] < stored


def test_large_files_are_reported_not_restored(chat, monkeypatch):
    workdir, history = chat
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    (workdir / "big.bin").write_bytes(b"0123456789")
    file_history.set_turn("chat-1", "u1")
    _edit("note.txt", "", "n\n")  # takes the baseline, with big.bin over the cap
    file_history.set_turn("chat-1", "u2")
    if os.name == "posix":
        _terminal("printf 'abcdefghijkl' > big.bin")
        report = _rewind(history, ["u2"])
        assert report.untracked == ["big.bin"]
        assert (workdir / "big.bin").read_bytes() == b"abcdefghijkl"


def test_the_route_previews_rewinds_and_refuses_while_generating(chat, monkeypatch):
    from fastapi import HTTPException

    from routes import chat_history
    from state import active_generations

    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    monkeypatch.setattr(chat_history, "get_chat_thread", lambda thread_id: {"id": thread_id})
    monkeypatch.setattr(active_generations, "active_thread_ids", lambda scope = None: set())

    def call(**body):
        request = chat_history.ChatRewindRequest(turn_ids = ["u1"], **body)
        return chat_history.rewind_thread_files("chat-1", request, current_subject = "user")

    preview = call(dry_run = True)
    assert (
        preview["has_changes"]
        and preview["deleted"] == ["a.txt"]
        and preview["undo_turn_id"] is None
    )
    assert (workdir / "a.txt").exists()

    monkeypatch.setattr(active_generations, "active_thread_ids", lambda scope = None: {"chat-1"})
    with pytest.raises(HTTPException) as refused:
        call()
    assert refused.value.status_code == 409

    monkeypatch.setattr(active_generations, "active_thread_ids", lambda scope = None: set())
    done = call()
    assert done["deleted"] == ["a.txt"] and done["undo_turn_id"]
    assert not (workdir / "a.txt").exists()


BUDGET = "rent,900\nfood,400\n"


def _reworded(workdir, between = lambda budget: None):
    budget = workdir / "budget.csv"
    budget.write_text(BUDGET, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("budget.csv", "rent,900", "rent,950")
    _edit("letter.md", "", "950 is too much\n")
    between(budget)
    file_history.set_turn("chat-1", "u1b")
    _edit("budget.csv", "food,400", "food,350")
    return budget


def test_an_earlier_wording_is_rewound_with_the_one_on_screen(chat, monkeypatch):
    workdir, history = chat
    budget = _reworded(workdir)
    report = _route_rewind(monkeypatch, ["u0", "u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == ["budget.csv"] and report["deleted"] == ["letter.md"]
    assert budget.read_text(encoding = "utf-8") == BUDGET
    again = _route_rewind(monkeypatch, ["u0", "u1b"], hidden_turn_ids = ["u1"])
    assert not again["undo_turn_id"]

    _rewind(history, [report["undo_turn_id"]])
    assert budget.read_text(encoding = "utf-8") == "rent,950\nfood,350\n"
    assert (workdir / "letter.md").exists()


@pytest.mark.parametrize(
    "by_hand",
    [
        BUDGET,
        BUDGET + "internet,40\n",
        "rent,950\nfood,400\ngym,30\n",
        "rent,925\nfood,400\n",
        "food,400\n",
    ],
    ids = ["put back", "put back and added to", "added to", "same line", "line removed"],
)
@pytest.mark.parametrize("rewound", [False, True])
def test_a_file_changed_by_hand_between_two_wordings_goes_back_to_that(
    chat, monkeypatch, by_hand, rewound
):
    workdir, history = chat

    def between(budget):
        if rewound:
            _rewind(history, ["u1"])
        budget.write_text(by_hand, encoding = "utf-8")

    budget = _reworded(workdir, between)
    report = _route_rewind(monkeypatch, ["u0", "u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == ["budget.csv"] and report["conflicts"] == []
    again = _route_rewind(monkeypatch, ["u0", "u1b"], hidden_turn_ids = ["u1"])
    assert not again["undo_turn_id"]
    assert budget.read_text(encoding = "utf-8") == by_hand


@pytest.mark.parametrize("changed, gone", [("budget.csv", "letter.md"), ("letter.md", None)])
def test_a_file_changed_by_hand_after_both_wordings_is_listed_and_the_other_goes_back(
    chat, monkeypatch, changed, gone
):
    workdir, _history = chat
    budget = _reworded(workdir)
    with open(workdir / changed, "a", encoding = "utf-8") as file:
        file.write("typed later\n")

    report = _route_rewind(monkeypatch, ["u0", "u1b"], hidden_turn_ids = ["u1"])
    assert report["conflicts"] == [changed]
    assert report["deleted"] == ([gone] if gone else [])
    assert (budget.read_text(encoding = "utf-8") == BUDGET) is (changed != "budget.csv")
    assert (workdir / changed).read_text(encoding = "utf-8").endswith("typed later\n")


def test_a_line_typed_after_the_wording_on_screen_keeps_only_its_own_file(chat, monkeypatch):
    workdir, _history = chat
    budget = _reworded(workdir)
    budget.write_text("rent,950\nfood,350\ngym,30\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("budget.csv", "food,350", "food,300")

    report = _route_rewind(monkeypatch, ["u0", "u1b", "u2"], hidden_turn_ids = ["u1"])
    assert report["conflicts"] == ["budget.csv"] and report["deleted"] == ["letter.md"]


def test_a_file_deleted_by_hand_between_two_wordings_stays_deleted(chat, monkeypatch):
    workdir, _history = chat
    budget = workdir / "budget.csv"
    budget.write_text(BUDGET, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("budget.csv", "rent,900", "rent,950")
    _edit("letter.md", "", "950 is too much\n")
    budget.unlink()
    file_history.set_turn("chat-1", "u1b")
    _edit("budget.csv", "", "food,350\n")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["deleted"] == ["budget.csv"]
    again = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert not again["undo_turn_id"] and not budget.exists()


def test_a_large_file_replaced_by_hand_between_two_wordings_is_kept(chat, monkeypatch):
    workdir, _history = chat
    data = workdir / "data.csv"
    data.write_text("mine\n", encoding = "utf-8")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('data.csv', 'w').write('m' * 20)"}, session_id = "s")
    data.write_text("h" * 30, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1b")
    shorten = "s = open('data.csv').read(); open('data.csv', 'w').write(s[:5])"
    execute_tool("python", {"code": shorten}, session_id = "s")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == []
    assert data.read_text(encoding = "utf-8") == "hhhhh"


@pytest.mark.skipif(os.name != "posix", reason = "needs file modes")
def test_a_script_made_executable_between_two_wordings_stays_executable(chat, monkeypatch):
    workdir, _history = chat
    script = workdir / "run.sh"
    script.write_text("echo a\n", encoding = "utf-8")
    script.chmod(0o644)
    file_history.set_turn("chat-1", "u1")
    _edit("run.sh", "echo a", "echo b")
    script.chmod(0o755)
    file_history.set_turn("chat-1", "u1b")
    execute_tool("python", {"code": "import os; os.remove('run.sh')"}, session_id = "s")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["recreated"] == ["run.sh"]
    assert script.read_text(encoding = "utf-8") == "echo b\n"
    assert script.stat().st_mode & 0o777 == 0o755


def test_what_an_earlier_rewind_took_back_does_not_return(chat, monkeypatch):
    workdir, history = chat
    budget = workdir / "budget.csv"
    budget.write_text(BUDGET, encoding = "utf-8")
    file_history.set_turn("chat-1", "u0")
    _edit("budget.csv", "rent,900", "rent,950")
    file_history.set_turn("chat-1", "u2")
    _edit("budget.csv", "food,400", "food,350")
    _rewind(history, ["u0", "u2"])
    file_history.set_turn("chat-1", "u2b")
    _edit("letter.md", "", "x\n")

    report = _route_rewind(monkeypatch, ["u1", "u2b"], hidden_turn_ids = ["u2"])
    assert report["deleted"] == ["letter.md"]
    assert budget.read_text(encoding = "utf-8") == BUDGET


def test_an_earlier_wording_does_not_keep_a_file_on_screen_from_going_back(chat, monkeypatch):
    workdir, _history = chat
    notes, extra = workdir / "notes.md", workdir / "extra.md"
    notes.write_text("mine\nkeep\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    move = "open('notes.md', 'w').write('keep\\n'); open('extra.md', 'w').write('mine\\n')"
    execute_tool("python", {"code": move}, session_id = "s")
    file_history.set_turn("chat-1", "u1b")
    _edit("extra.md", "mine", "mine\nmore")
    notes.write_text("keep\ntyped\n", encoding = "utf-8")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == ["extra.md"]
    assert extra.read_text(encoding = "utf-8") == "mine\n"


def test_a_skipped_file_in_one_folder_does_not_hide_one_in_another(chat, monkeypatch, tmp_path):
    workdir, _history = chat
    other = tmp_path / "other"
    other.mkdir()
    file_history.set_turn("chat-1", "u1b")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(other))
    _edit("extra.md", "", "draft\n")
    (other / "extra.md").write_text("typed later\n", encoding = "utf-8")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    notes, extra = workdir / "notes.md", workdir / "extra.md"
    notes.write_text("mine\nkeep\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    move = "open('notes.md', 'w').write('keep\\n'); open('extra.md', 'w').write('mine\\n')"
    execute_tool("python", {"code": move}, session_id = "s")
    file_history.set_turn("chat-1", "u1b")
    _edit("extra.md", "mine", "mine\nmore")
    notes.write_text("keep\ntyped\n", encoding = "utf-8")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == report["conflicts"] == ["extra.md"]
    assert extra.read_text(encoding = "utf-8") == "mine\n"
    assert (other / "extra.md").read_text(encoding = "utf-8") == "typed later\n"


@pytest.mark.skipif(os.name != "posix", reason = "needs links")
def test_a_kept_file_of_a_linked_folder_does_not_hold_up_its_namesake(chat, monkeypatch, tmp_path):
    workdir, _history = chat
    old = tmp_path / "old"
    for folder in (workdir / "docs", old / "docs"):
        folder.mkdir(parents = True)
        (folder / "plan.md").write_text("plan\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("docs/plan.md", "plan", "plan b")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(old))
    _edit("docs/plan.md", "plan", "plan c")
    (old / "docs").rename(tmp_path / "moved")
    (old / "docs").symlink_to(tmp_path / "moved", target_is_directory = True)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    file_history.set_turn("chat-1", "u1b")
    _edit("budget.csv", "", "food,350\n")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == report["conflicts"] == ["docs/plan.md"]
    assert (workdir / "docs" / "plan.md").read_text(encoding = "utf-8") == "plan\n"
    assert (tmp_path / "moved" / "plan.md").read_text(encoding = "utf-8") == "plan c\n"


@pytest.mark.parametrize("hidden", [[], ["u0"]])
def test_a_rewind_without_changes_in_an_earlier_wording_reads_no_history(chat, monkeypatch, hidden):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    monkeypatch.setattr(history, "_found_by_hidden", lambda *args: pytest.fail("read the history"))
    report = _route_rewind(monkeypatch, ["u1"], hidden_turn_ids = hidden)
    assert report["deleted"] == ["a.txt"] and not (workdir / "a.txt").exists()


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason = "needs links and folder permissions that bind"
)
@pytest.mark.parametrize(
    "problem",
    [
        "folder in its place",
        "link",
        "closed folder",
        "unreadable folder",
        "copy lost",
        "old folder gone",
        "old folder linked",
        "old folder busy",
    ],
)
def test_an_earlier_wording_that_cannot_go_back_holds_nothing_up(
    chat, monkeypatch, tmp_path, problem
):
    workdir, history = chat
    docs, old = workdir / "docs", tmp_path / "old"
    (tmp_path / "elsewhere").mkdir()
    for folder in (docs, old):
        folder.mkdir()
        (folder / "plan.md").write_text("plan\n", encoding = "utf-8")
    (workdir / "budget.csv").write_text(BUDGET, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    remove = {"code": "import os; os.remove('docs/plan.md')"}
    if problem.startswith("old"):
        monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(old))
        remove = {"code": "import os; os.remove('plan.md')"}
    execute_tool("python", remove, session_id = "s")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    if problem == "folder in its place":
        (docs / "plan.md").mkdir()
        (docs / "plan.md" / "mine.md").write_text("mine\n", encoding = "utf-8")
    elif problem == "link":
        docs.rmdir()
        docs.symlink_to(tmp_path / "elsewhere", target_is_directory = True)
    elif problem == "closed folder":
        docs.chmod(0o555)
    elif problem == "unreadable folder":
        docs.chmod(0o333)
    elif problem == "copy lost":
        os.remove(history._blob_path(hashlib.sha256(b"plan\n").hexdigest()))
    elif problem == "old folder gone":
        old.rename(tmp_path / "moved")
    elif problem == "old folder linked":
        old.rename(tmp_path / "moved")
        old.symlink_to(tmp_path / "moved", target_is_directory = True)
    elif problem == "old folder busy":
        monkeypatch.setitem(tools._workdir_calls, str(old), 1)
    file_history.set_turn("chat-1", "u1b")
    _edit("budget.csv", "food,400", "food,350")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    docs.chmod(0o755)
    assert report["restored"] == ["budget.csv"]
    assert report["conflicts"] == report["errors"] == []
    if problem != "folder in its place":
        talked = _route_rewind(monkeypatch, ["u2"], hidden_turn_ids = ["u1"], dry_run = True)
        assert not talked["has_changes"] or problem in ("closed folder", "unreadable folder")


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason = "needs permissions that bind")
@pytest.mark.parametrize("locked", ["docs", "docs/deep"])
def test_a_folder_that_cannot_be_opened_on_the_way_counts_as_locked(tmp_path, locked):
    (tmp_path / "docs" / "deep").mkdir(parents = True)
    file_history._require_writable(str(tmp_path), "docs/deep/plan.md")
    (tmp_path / locked).chmod(0o333)
    try:
        with pytest.raises(OSError):
            file_history._require_writable(str(tmp_path), "docs/deep/plan.md")
    finally:
        (tmp_path / locked).chmod(0o755)


def test_an_earlier_wording_that_ran_beside_another_chat_stays_as_it_is(chat, monkeypatch):
    workdir, _history = chat
    budget = workdir / "budget.csv"
    budget.write_text(BUDGET, encoding = "utf-8")
    file_history.set_turn("chat-2", "v1")
    stop = _serve("chat-2")
    file_history.set_turn("chat-1", "u1")
    _edit("letter.md", "", "either chat's\n")
    stop()
    file_history.set_turn("chat-1", "u1b")
    _edit("budget.csv", "food,400", "food,350")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["restored"] == ["budget.csv"] and report["conflicts"] == []
    assert (workdir / "letter.md").exists()


def test_a_folder_with_the_name_of_an_earlier_wordings_file_still_gets_its_files_back(
    chat, monkeypatch
):
    workdir, _history = chat
    (workdir / "notes").write_text("old\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "import os; os.remove('notes')"}, session_id = "s")
    (workdir / "notes").mkdir()
    (workdir / "notes" / "mine.md").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1b")
    execute_tool("python", {"code": "import os; os.remove('notes/mine.md')"}, session_id = "s")

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert report["recreated"] == ["notes/mine.md"]
    assert (workdir / "notes" / "mine.md").read_text(encoding = "utf-8") == "mine\n"


def test_rewind_keeps_the_manual_copy_when_the_project_moves_to_a_subfolder(chat, monkeypatch):
    workdir, history = chat
    sub = workdir / "sub"
    sub.mkdir()
    notes = sub / "notes.md"
    for folder, turn, text in ((workdir, "u1", "original"), (sub, "u1b", "manual")):
        notes.write_text(text, encoding = "utf-8")
        token = history.begin("chat-1", str(folder), turn, _walk(str(folder))[0])
        notes.unlink()
        history.end(token, {})

    report = _route_rewind(monkeypatch, ["u1b"], hidden_turn_ids = ["u1"])
    assert notes.read_text(encoding = "utf-8") == "manual"
    assert report["recreated"] == ["notes.md"] and not report["conflicts"]


def test_a_walk_cut_short_by_the_folder_cap_is_not_complete(chat, monkeypatch):
    workdir, _history = chat
    for name in ("a", "b", "c"):
        (workdir / name).mkdir()
        (workdir / name / "f.txt").write_text(name, encoding = "utf-8")
    assert _walk(str(workdir))[1] is True
    # Fewer files than the file cap, so only the folder cap can say the walk missed some.
    monkeypatch.setattr(tools, "_MAX_HISTORY_DIRS", 2)
    assert _walk(str(workdir))[1] is False


def test_a_damaged_copy_is_one_files_error_not_a_failed_rewind(chat):
    workdir, history = chat
    (workdir / "a.txt").write_text("a" * 4096, encoding = "utf-8")
    (workdir / "b.txt").write_text("b" * 4096, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "a" * 4096, "x")
    _edit("b.txt", "b" * 4096, "y")
    for blob in Path(history.objects).glob("??/*"):
        payload = blob.read_bytes()
        if payload[:1] != b"R":
            blob.write_bytes(payload[:1] + b"\0garbage")
    report = _rewind(history, ["u1"])
    assert report.errors and all("damaged" in error for error in report.errors)


def test_the_cap_counts_history_not_the_folders_current_files(chat, monkeypatch):
    workdir, history = chat
    (workdir / "big.txt").write_text("z" * 1000, encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("app.py", "", "x = 1\n")
    monkeypatch.setattr(file_history, "GLOBAL_CAP_BYTES", 1)
    history.gc()
    # Only the current images (big.txt, app.py) are over the cap, and they cannot be dropped.
    assert history._db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] >= 1


def test_edit_file_still_works_when_history_cannot_open(chat, monkeypatch):
    workdir, _history = chat

    def broken():
        raise OSError("read-only")

    monkeypatch.setattr(file_history, "store", broken)
    file_history.set_turn("chat-1", "u1")
    _edit("app.py", "", "x = 1\n")
    assert (workdir / "app.py").read_text(encoding = "utf-8") == "x = 1\n"


def test_a_file_written_while_another_chats_call_ran_is_a_conflict(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("seed.txt", "", "s\n")  # takes the folder's baseline
    mine = history.begin("chat-1", str(workdir), "u2", _walk(str(workdir))[0])
    theirs = history.begin("chat-2", str(workdir), "v1", _walk(str(workdir))[0])
    (workdir / "theirs.txt").write_text("2\n", encoding = "utf-8")
    history.end(mine, _walk(str(workdir))[0])
    history.end(theirs, _walk(str(workdir))[0])
    report = _rewind(history, ["u2"])
    assert report.conflicts == ["theirs.txt"] and report.deleted == []
    assert (workdir / "theirs.txt").read_text(encoding = "utf-8") == "2\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a symlink")
def test_a_folder_swapped_for_a_link_is_never_written_through(chat, tmp_path):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "1\n")
    _edit("a.txt", "1", "2")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.txt").write_text("2\n", encoding = "utf-8")
    workdir.rename(tmp_path / "moved")
    workdir.symlink_to(elsewhere, target_is_directory = True)
    report = history.rewind("chat-1", ["u1"], _walk)
    assert report.errors and (elsewhere / "a.txt").read_text(encoding = "utf-8") == "2\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a symlink")
def test_a_parent_swapped_for_a_link_mid_write_is_not_written_through(tmp_path, monkeypatch):
    # Swapped after the parents were checked and before the temp file opens.
    workdir = tmp_path / "sandbox"
    (workdir / "a").mkdir(parents = True)
    outside = tmp_path / "outside"
    outside.mkdir()
    uuid4 = file_history.uuid.uuid4

    def swap_then_uuid():
        monkeypatch.setattr(file_history.uuid, "uuid4", uuid4)
        (workdir / "a").rename(workdir / "real")
        os.symlink(outside, workdir / "a")
        return uuid4()

    monkeypatch.setattr(file_history.uuid, "uuid4", swap_then_uuid)
    try:
        file_history._safe_write(str(workdir), "a/f.txt", b"restored\n", 0o644)
    except OSError:
        pass
    assert os.listdir(outside) == []


@pytest.mark.skipif(os.name != "posix", reason = "no dir_fd on Windows")
def test_the_folder_walk_refuses_a_link_at_any_step(tmp_path):
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "link")
    with pytest.raises(OSError):
        file_history.open_dir_below(str(tmp_path), ["link"], create_dirs = False)
    with pytest.raises(OSError):
        file_history.open_dir_below(str(tmp_path / "link"), [], create_dirs = False)


def test_deleting_a_chat_that_only_read_files_releases_its_baseline(chat):
    workdir, history = chat
    (workdir / "data.csv").write_text("a,b\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "print(open('data.csv').read())"}, session_id = "s")
    assert history._db.execute("SELECT COUNT(*) FROM workdir_state").fetchone()[0] == 1
    history.delete_chat("chat-1")
    assert history._db.execute("SELECT COUNT(*) FROM workdir_state").fetchone()[0] == 0
    assert history._db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 0


def test_an_edit_missed_by_a_capped_first_walk_restores_the_original(chat, monkeypatch):
    workdir, history = chat
    (workdir / "a").mkdir()
    (workdir / "z").mkdir()
    (workdir / "z" / "keep.txt").write_text("original\n", encoding = "utf-8")
    monkeypatch.setattr(tools, "_MAX_HISTORY_DIRS", 1)
    file_history.set_turn("chat-1", "u1")
    _edit("z/keep.txt", "original", "changed")
    report = _rewind(history, ["u1"])
    assert report.restored == ["z/keep.txt"] and report.deleted == []
    assert (workdir / "z" / "keep.txt").read_text(encoding = "utf-8") == "original\n"


def test_a_blob_file_without_its_row_gets_the_row_back(chat):
    _workdir, history = chat
    digest = history._put_blob(b"hello" * 100)
    history._db.execute("DELETE FROM blobs WHERE hash=?", (digest,))
    history._put_blob(b"hello" * 100)
    assert (
        history._db.execute("SELECT COUNT(*) FROM blobs WHERE hash=?", (digest,)).fetchone()[0] == 1
    )


def test_retention_runs_once_enough_bytes_are_stored(chat, monkeypatch):
    _workdir, history = chat
    monkeypatch.setattr(file_history, "GC_AFTER_BYTES", 1)
    ran = []
    monkeypatch.setattr(history, "gc", lambda: ran.append(1))
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "first\n")
    _edit("a.txt", "first", "second")
    assert ran


def test_close_store_releases_the_index(tmp_path, monkeypatch):
    root = tmp_path / "file_history"
    history = file_history.FileHistory(str(root))
    monkeypatch.setitem(file_history._stores, str(root), history)
    file_history.close_store(root)
    assert str(root) not in file_history._stores
    with pytest.raises(Exception):
        history._db.execute("SELECT 1")


def test_one_call_stores_at_most_its_byte_budget(chat, monkeypatch):
    _workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("seed.txt", "", "s\n")  # the baseline
    monkeypatch.setattr(file_history, "CALL_BUDGET_BYTES", 1500)
    execute_tool(
        "python",
        {"code": "import os\nfor i in range(4): open(f'f{i}.bin', 'wb').write(os.urandom(1000))"},
        session_id = "s",
    )
    kinds = dict(
        history._db.execute("SELECT rel_path, kind FROM workdir_state WHERE rel_path LIKE 'f%'")
    )
    assert sorted(kinds.values()).count("blob") == 1 and len(kinds) == 4


def test_an_upload_during_a_call_is_never_undone_with_it(chat):
    import contextvars
    import threading
    import time

    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("seed.txt", "", "s\n")  # the baseline
    worker = threading.Thread(
        target = contextvars.copy_context().run,
        args = (
            execute_tool,
            "python",
            {"code": "import time; open('out.txt', 'w').write('x'); time.sleep(2)"},
        ),
        kwargs = {"session_id": "s"},
    )
    worker.start()
    time.sleep(0.8)
    tools.save_sandbox_upload("s", "upload.txt", [b"mine\n"])
    worker.join()
    report = _rewind(history, ["u1"])
    assert "upload.txt" in report.conflicts
    assert (workdir / "upload.txt").read_text(encoding = "utf-8") == "mine\n"


@pytest.mark.parametrize(
    "name, arguments",
    [
        (
            "python",
            {
                "background": True,
                "code": "import os, time\nopen('built.txt', 'w').write('b')\n"
                "while not os.path.exists('.signal/end'): time.sleep(0.1)\n"
                "open('late.txt', 'w').write('l')",
            },
        ),
        pytest.param(
            "terminal",
            {
                "command": "printf b > built.txt; until [ -e .signal/end ]; do sleep 0.1; done;"
                " printf l > late.txt"
            },
            marks = pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell"),
        ),
    ],
)
def test_files_saved_while_a_background_command_ran_are_kept(chat, name, arguments):
    from core.inference import tool_tasks

    workdir, history = chat
    (workdir / ".signal").mkdir()
    notes = workdir / "notes.md"
    notes.write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "original", "one")
    file_history.set_turn("chat-1", "u2")
    execute_tool(
        name, arguments, session_id = "s", thread_id = "chat-1", timeout = 5, background_tasks = True
    )
    [task] = [t for t in tool_tasks.thread_tasks("chat-1") if t.running()]
    notes.write_text("one\nsaved by hand\n", encoding = "utf-8")
    (workdir / "mine.txt").write_text("mine\n", encoding = "utf-8")
    (workdir / ".signal" / "end").touch()
    assert task.done.wait(30)

    report = _rewind(history, ["u2"])
    assert report.deleted == ["built.txt"] and report.restored == []
    # late.txt too: nothing says which of the three the command wrote.
    assert report.conflicts == ["late.txt", "mine.txt", "notes.md"]
    assert _rewind(history, [report.undo_turn_id]).recreated == ["built.txt"]
    assert _rewind(history, ["u1"]).conflicts == ["notes.md"]
    assert notes.read_text(encoding = "utf-8") == "one\nsaved by hand\n"
    assert (workdir / "mine.txt").read_text(encoding = "utf-8") == "mine\n"


def test_a_call_after_the_handoff_leaves_what_ran_before_it_restorable(chat):
    from core.inference import tool_tasks

    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    code = "import time; open('built.txt', 'w').write('b'); time.sleep(60)"
    execute_tool(
        "python",
        {"code": code, "background": True},
        session_id = "s",
        thread_id = "chat-1",
        timeout = 60,
        background_tasks = True,
    )
    execute_tool("python", {"code": "print(1)"}, session_id = "s")
    with pytest.raises(file_history.RewindBusy):
        _rewind(history, ["u1"])
    [task] = [t for t in tool_tasks.thread_tasks("chat-1") if t.running()]
    task.stop("user")
    assert task.done.wait(30)
    assert _rewind(history, ["u1"]).deleted == ["built.txt"]
    assert not (workdir / "built.txt").exists()


def _serve(chat_id = "chat-1"):
    from core.inference import tool_tasks

    execute_tool(
        "terminal",
        {"command": f'"{sys.executable}" -c "import time; time.sleep(60)"', "background": True},
        session_id = "s",
        thread_id = chat_id,
        timeout = 60,
        background_tasks = True,
    )
    [task] = [t for t in tool_tasks.thread_tasks(chat_id) if t.running()]

    def stop():
        task.stop("user")
        assert task.done.wait(30)

    return stop


@pytest.mark.parametrize("by_hand", ["", "by hand\n"])
def test_edits_beside_the_chats_own_server_are_rewound(chat, by_hand):
    workdir, history = chat
    page = workdir / "index.html"
    page.write_text("<h1>Hello</h1>\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    stop = _serve()
    page.write_text("<h1>Hello</h1>\n" + by_hand, encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("index.html", "Hello", "Goodbye")
    _edit("style.css", "", "h1{color:red}\n")
    stop()

    report = _rewind(history, ["u2"])
    assert (report.restored, report.deleted, report.conflicts) == (
        ["index.html"],
        ["style.css"],
        [],
    )
    assert page.read_text(encoding = "utf-8") == "<h1>Hello</h1>\n" + by_hand
    undo = _rewind(history, [report.undo_turn_id])
    assert (undo.restored, undo.recreated) == (["index.html"], ["style.css"])


def test_text_saved_after_an_edit_beside_a_server_is_kept(chat):
    workdir, history = chat
    page = workdir / "index.html"
    page.write_text("<h1>Hello</h1>\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    stop = _serve()
    file_history.set_turn("chat-1", "u2")
    _edit("index.html", "Hello", "Goodbye")
    page.write_text("<h1>Goodbye</h1>\nby hand\n", encoding = "utf-8")
    stop()

    assert _rewind(history, ["u2"]).conflicts == ["index.html"]
    assert page.read_text(encoding = "utf-8") == "<h1>Goodbye</h1>\nby hand\n"


def test_edits_beside_another_chats_server_are_left_alone(chat):
    workdir, history = chat
    (workdir / "index.html").write_text("<h1>Hello</h1>\n", encoding = "utf-8")
    file_history.set_turn("chat-2", "v1")
    stop = _serve("chat-2")
    file_history.set_turn("chat-1", "u1")
    _edit("index.html", "Hello", "Goodbye")
    stop()

    assert _rewind(history, ["u1"]).conflicts == ["index.html"]


@pytest.mark.parametrize("their_paths", [None, {"index.html"}])
def test_every_call_that_overlaps_another_chats_is_flagged(chat, their_paths):
    workdir, history = chat
    calls = {
        "server": ("chat-1", None),
        "edit": ("chat-1", {"index.html"}),
        "theirs": ("chat-2", their_paths),
    }
    for order in sorted(set(itertools.permutations([*calls] * 2))):
        tokens, met = {}, {name: set() for name in calls}
        active = []
        for name in order:
            chat_id, paths = calls[name]
            if name in tokens:
                active.remove(name)
                history.end(tokens[name], {}, paths)
                continue
            tokens[name] = history.begin(chat_id, str(workdir), "u1", {}, paths)
            for other in active:
                met[name].add(other)
                met[other].add(name)
            active.append(name)
        for name, others in met.items():
            if any(calls[other][0] != calls[name][0] for other in others):
                assert tokens[name].ambiguous, (order, name)
        if met["edit"] == {"server"} and order.index("server") < order.index("edit"):
            assert not tokens["edit"].ambiguous, order


def test_text_another_chat_adds_during_an_edit_beside_a_server_is_kept(chat):
    workdir, history = chat
    page = workdir / "index.html"
    page.write_text("<h1>Hello</h1>\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    stop = _serve()
    file_history.set_turn("chat-1", "u2")
    edit = tools._history_begin_file("s", str(page))
    theirs = history.begin("chat-2", str(workdir), "v1", _walk(workdir)[0])
    page.write_text("<h1>Goodbye</h1>\ntheirs\n", encoding = "utf-8")
    tools._history_end_file(edit)
    history.end(theirs, _walk(workdir)[0])
    stop()

    assert _rewind(history, ["u2"]).conflicts == ["index.html"]
    assert page.read_text(encoding = "utf-8") == "<h1>Goodbye</h1>\ntheirs\n"


def _route_rewind(monkeypatch, turn_ids, **body):
    from routes import chat_history
    from state import active_generations

    monkeypatch.setattr(chat_history, "get_chat_thread", lambda thread_id: {"id": thread_id})
    monkeypatch.setattr(active_generations, "active_thread_ids", lambda scope = None: set())
    request = chat_history.ChatRewindRequest(turn_ids = turn_ids, **body)
    return chat_history.rewind_thread_files("chat-1", request, current_subject = "user")


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_files_deep_in_the_folder_are_rewound(chat, monkeypatch):
    workdir, _history = chat
    route = workdir / "web" / "src" / "app" / "api" / "route.ts"
    helpers = workdir / "src" / "app" / "core" / "util" / "helpers.py"
    for path in (route, helpers):
        path.parent.mkdir(parents = True)
        path.write_text("v1\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _terminal("printf 'v2\\n' > web/src/app/api/route.ts")
    _edit("src/app/core/util/helpers.py", "v1", "v2")

    preview = _route_rewind(monkeypatch, ["u1"], dry_run = True)
    assert preview["restored"] == ["src/app/core/util/helpers.py", "web/src/app/api/route.ts"]
    assert _route_rewind(monkeypatch, ["u1"])["restored"] == preview["restored"]
    assert route.read_text(encoding = "utf-8") == helpers.read_text(encoding = "utf-8") == "v1\n"


def test_edit_file_changes_inside_dot_folders_are_rewound(chat):
    workdir, history = chat
    ci = workdir / ".github" / "workflows" / "ci.yml"
    ci.parent.mkdir(parents = True)
    ci.write_text("on: push\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit(".github/workflows/ci.yml", "on: push", "on: [push, pull_request]")
    execute_tool("python", {"code": "open('app.py', 'w').write('x = 1')"}, session_id = "s")

    preview = _rewind(history, ["u1"], dry_run = True)
    assert preview.restored == [".github/workflows/ci.yml"] and preview.deleted == ["app.py"]
    assert _rewind(history, ["u1"]).restored == [".github/workflows/ci.yml"]
    assert ci.read_text(encoding = "utf-8") == "on: push\n"


def test_a_dot_folder_file_recreated_by_hand_is_a_conflict(chat):
    workdir, history = chat
    ci = workdir / ".github" / "ci.yml"
    ci.parent.mkdir()
    ci.write_text("a\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit(".github/ci.yml", "a", "b")
    file_history.set_turn("chat-1", "u2")
    execute_tool("python", {"code": "import os; os.remove('.github/ci.yml')"}, session_id = "s")
    ci.write_text("user\n", encoding = "utf-8")

    assert _rewind(history, ["u2"]).conflicts == [".github/ci.yml"]
    assert ci.read_text(encoding = "utf-8") == "user\n"

    ci.unlink()
    report = _rewind(history, ["u2"])
    assert report.recreated == [".github/ci.yml"]
    assert _rewind(history, [report.undo_turn_id]).deleted == [".github/ci.yml"]
    assert not ci.exists()
    assert _rewind(history, ["u2"]).recreated == [".github/ci.yml"]
    ci.write_text("user\n", encoding = "utf-8")
    assert _rewind(history, ["u1"]).conflicts == [".github/ci.yml"]
    assert ci.read_text(encoding = "utf-8") == "user\n"


def test_a_rename_that_only_changes_case_is_rewound(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('Readme.md', 'w').write('keep')"}, session_id = "s")
    file_history.set_turn("chat-1", "u2")
    execute_tool(
        "python", {"code": "import os; os.rename('Readme.md', 'README.md')"}, session_id = "s"
    )

    _rewind(history, ["u2"])
    assert [p.name for p in workdir.iterdir() if p.name.lower() == "readme.md"] == ["Readme.md"]
    assert (workdir / "Readme.md").read_text(encoding = "utf-8") == "keep"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_a_file_past_the_download_card_walk_is_rewound(chat, monkeypatch):
    workdir, _history = chat
    names = [f"d{d:02}/f{f:03}.txt" for d in range(25) for f in range(100)]
    for name in names:
        (workdir / name).parent.mkdir(exist_ok = True)
        (workdir / name).write_text("v1\n", encoding = "utf-8")
    listed = tools._snapshot_workdir_files(str(workdir))
    missed = next(name for name in names if name not in listed)
    file_history.set_turn("chat-1", "u1")
    _terminal(f"printf 'v2\\n' > {missed}")

    assert _route_rewind(monkeypatch, ["u1"])["restored"] == [missed]
    assert (workdir / missed).read_text(encoding = "utf-8") == "v1\n"


def test_a_large_scratch_folder_does_not_hide_a_deletion(chat, monkeypatch):
    workdir, history = chat
    (workdir / "keep.txt").write_text("v1\n", encoding = "utf-8")
    cache = workdir / tools._SANDBOX_TEMP_DIRNAME / "torchinductor_user" / "fx" / "ab" / "cd"
    cache.mkdir(parents = True)
    for i in range(60):
        (cache / f"{i}.py").write_text("x\n", encoding = "utf-8")
    monkeypatch.setattr(tools, "_MAX_HISTORY_FILES", 50)
    assert _walk(str(workdir))[1] is True
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "import os; os.remove('keep.txt')"}, session_id = "s")

    assert _rewind(history, ["u1"]).recreated == ["keep.txt"]
    assert (workdir / "keep.txt").read_text(encoding = "utf-8") == "v1\n"


def test_an_upload_during_the_last_walk_is_never_undone_with_it(chat, monkeypatch):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("seed.txt", "", "s\n")  # the baseline
    real_walk, walks = tools._snapshot_workdir_views, []

    def walk_with_an_upload(path, views):
        walks.append(True in views)
        if True in views and walks.count(True) == 2:
            tools.save_sandbox_upload("s", "upload.txt", [b"mine\n"])
        return real_walk(path, views)

    monkeypatch.setattr(tools, "_snapshot_workdir_views", walk_with_an_upload)
    execute_tool("python", {"code": "open('out.txt', 'w').write('x')"}, session_id = "s")
    monkeypatch.setattr(tools, "_snapshot_workdir_views", real_walk)

    report = _rewind(history, ["u1"])
    assert "upload.txt" in report.conflicts
    assert (workdir / "upload.txt").read_text(encoding = "utf-8") == "mine\n"


def test_a_rewind_after_a_capped_walk_keeps_a_later_user_edit(chat):
    workdir, history = chat
    (workdir / "src").mkdir()
    keep = workdir / "src" / "keep.txt"
    keep.write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("src/keep.txt", "original", "model")
    keep.write_text("user later edit\n", encoding = "utf-8")

    def capped(wd):  # a walk whose budget ran out before src/
        snap, _complete = _walk(wd)
        return {rel: key for rel, key in snap.items() if not rel.startswith("src/")}, False

    report = history.rewind("chat-1", ["u1"], capped)
    assert report.conflicts == ["src/keep.txt"]
    assert keep.read_text(encoding = "utf-8") == "user later edit\n"


def test_a_probe_of_a_missed_file_keeps_its_content_digest(chat):
    workdir, history = chat
    (workdir / "keep.txt").write_text("same\n", encoding = "utf-8")
    info = (workdir / "keep.txt").stat()
    history._walk_sync(str(workdir), lambda wd: ({"keep.txt": (1, info.st_size, "d1")}, True))
    history._walk_sync(str(workdir), lambda wd: ({}, False))  # capped: keep.txt is probed
    assert history._load_state(os.path.realpath(str(workdir)))["keep.txt"].digest == "d1"


def test_a_probe_past_the_budget_does_not_mark_an_unchanged_file(chat, monkeypatch):
    workdir, history = chat
    root = os.path.realpath(str(workdir))
    (workdir / "keep.txt").write_text("same\n", encoding = "utf-8")
    info = (workdir / "keep.txt").stat()
    history._walk_sync(
        root, lambda wd: ({"keep.txt": (info.st_mtime_ns, info.st_size, "d1")}, True)
    )
    monkeypatch.setattr(file_history, "CALL_BUDGET_BYTES", 1)
    assert history._sync(root, {}, complete = False) == {}
    assert history._load_state(root)["keep.txt"].kind == "blob"
    (workdir / "keep.txt").write_text("mine\n", encoding = "utf-8")
    os.utime(workdir / "keep.txt", ns = (info.st_atime_ns, info.st_mtime_ns))
    assert list(history._sync(root, {}, complete = False)) == ["keep.txt"]


def _write_as(author, path, text):
    if author == "user":
        path.write_text(text, encoding = "utf-8")
        return
    file_history.set_turn("chat-2", "v1")
    execute_tool("python", {"code": f"open({path.name!r}, 'w').write({text!r})"}, session_id = "s")


@pytest.mark.parametrize("author", ["user", "another chat"])
@pytest.mark.parametrize("made_by_the_chat", [False, True])
def test_text_added_between_two_edits_is_kept(chat, author, made_by_the_chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    if not made_by_the_chat:
        notes.write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "" if made_by_the_chat else "original", "one")
    _edit("other.md", "", "x\n")
    _write_as(author, notes, "one\nadded by hand\n")
    file_history.set_turn("chat-1", "u2")
    _edit("notes.md", "one", "second")

    for dry_run in (True, False):
        report = _rewind(history, ["u1", "u2"], dry_run = dry_run)
        assert report.conflicts == ["notes.md"] and report.deleted == ["other.md"]
    assert notes.read_text(encoding = "utf-8") == "second\nadded by hand\n"
    assert _rewind(history, [report.undo_turn_id]).recreated == ["other.md"]

    report = _rewind(history, ["u2"])
    assert report.restored == ["notes.md"]
    assert notes.read_text(encoding = "utf-8") == "one\nadded by hand\n"
    assert _rewind(history, ["u1"]).conflicts == ["notes.md"]
    assert _rewind(history, [report.undo_turn_id]).restored == ["notes.md"]
    assert notes.read_text(encoding = "utf-8") == "second\nadded by hand\n"


def test_edits_by_every_tool_over_several_turns_rewind_together(chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    notes.write_text("v0\n", encoding = "utf-8")
    append = "f = open('notes.md', 'a'); f.write('py\\n'); f.close()"
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "v0", "first")
    execute_tool("python", {"code": append}, session_id = "s")
    kept = notes.read_bytes()
    notes.write_text("scratch\n", encoding = "utf-8")
    assert _rewind(history, ["u1"], dry_run = True).conflicts == ["notes.md"]
    notes.write_bytes(kept)
    file_history.set_turn("chat-1", "u2")
    execute_tool("python", {"code": append}, session_id = "s")
    file_history.set_turn("chat-1", "u3")
    _edit("notes.md", "first", "v3")

    report = _rewind(history, ["u1", "u2", "u3"])
    assert report.restored == ["notes.md"] and report.conflicts == []
    assert notes.read_text(encoding = "utf-8") == "v0\n"
    assert _rewind(history, [report.undo_turn_id]).restored == ["notes.md"]
    assert notes.read_text(encoding = "utf-8").split() == ["v3", "py", "py"]


def test_hand_written_text_the_chat_then_moved_is_kept(chat):
    workdir, history = chat
    (workdir / "draft.md").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("draft.md", "original", "one")
    (workdir / "draft.md").write_text("one\nadded by hand\n", encoding = "utf-8")
    for turn, src, dst in (("u2", "draft.md", "notes.md"), ("u3", "notes.md", "final.md")):
        file_history.set_turn("chat-1", turn)
        execute_tool("python", {"code": f"import os; os.rename({src!r}, {dst!r})"}, session_id = "s")

    report = _rewind(history, ["u1", "u2", "u3"])
    assert report.recreated == ["draft.md"] and report.deleted == ["final.md"]
    assert (workdir / "draft.md").read_text(encoding = "utf-8") == "one\nadded by hand\n"
    _rewind(history, [report.undo_turn_id])
    assert not (workdir / "draft.md").exists() and (workdir / "final.md").exists()
    assert _rewind(history, ["u2", "u3"]).recreated == ["draft.md"]
    assert (workdir / "draft.md").read_text(encoding = "utf-8") == "one\nadded by hand\n"


def test_a_large_file_replaced_by_hand_between_two_edits_is_kept(chat, monkeypatch):
    workdir, history = chat
    data = workdir / "data.csv"
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('data.csv', 'w').write('m' * 20)"}, session_id = "s")
    data.write_text("h" * 30, encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    execute_tool(
        "python",
        {"code": "s = open('data.csv').read(); open('data.csv', 'w').write(s[:5])"},
        session_id = "s",
    )

    assert _rewind(history, ["u1", "u2"]).conflicts == ["data.csv"]
    assert data.read_text(encoding = "utf-8") == "hhhhh"


def test_a_file_shared_in_a_later_turn_is_kept_by_an_earlier_rewind(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "mine\n")
    mine = history.begin("chat-1", str(workdir), "u2", _walk(str(workdir))[0])
    theirs = history.begin("chat-2", str(workdir), "v1", _walk(str(workdir))[0])
    (workdir / "notes.md").write_text("theirs\n", encoding = "utf-8")
    history.end(mine, _walk(str(workdir))[0])
    history.end(theirs, _walk(str(workdir))[0])

    assert _rewind(history, ["u2"]).conflicts == ["notes.md"]
    assert _rewind(history, ["u1"]).conflicts == ["notes.md"]
    assert (workdir / "notes.md").read_text(encoding = "utf-8") == "theirs\n"


def test_a_write_past_the_walk_cap_is_still_the_chats_own(chat, monkeypatch):
    workdir, history = chat
    (workdir / "src").mkdir()
    keep = workdir / "src" / "keep.txt"
    keep.write_text("v0\n", encoding = "utf-8")
    monkeypatch.setattr(tools, "_MAX_HISTORY_DIRS", 1)
    file_history.set_turn("chat-1", "u1")
    _edit("src/keep.txt", "v0", "first")
    execute_tool("python", {"code": "open('src/keep.txt', 'w').write('v2\\n')"}, session_id = "s")
    file_history.set_turn("chat-1", "u2")
    _edit("src/keep.txt", "v2", "third")

    assert _rewind(history, ["u1", "u2"]).restored == ["src/keep.txt"]
    assert keep.read_text(encoding = "utf-8") == "v0\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
@pytest.mark.parametrize(
    "by_hand", ["original\n", "one\nadded by hand\n", "    one\n", "one\none\n"]
)
@pytest.mark.parametrize(
    "calls",
    [
        [("u2", "cp draft.md final.md; mv draft.md unsloth-tmp/")],
        [("u2", "cp draft.md final.md"), ("u2", "mv draft.md unsloth-tmp/")],
        [("u2", "cp draft.md final.md"), ("u3", "mv draft.md unsloth-tmp/")],
        [("u2", "mv draft.md final.md")],
        [("u2", "mv draft.md unsloth-tmp/"), ("u3", "mv unsloth-tmp/draft.md final.md")],
        [("u2", "cp draft.md final.md"), ("u3", "echo stub > draft.md")],
        [("u2", "sed 's/^/> /' draft.md > final.md; echo stub > draft.md")],
        [("u2", "cp draft.md final.md; echo stub > draft.md"), ("u3", "echo more >> final.md")],
        [
            ("u2", "cat plain.md draft.md > part.md"),
            ("u2", "mv part.md final.md"),
            ("u3", "mv draft.md unsloth-tmp/"),
        ],
    ],
    ids = [
        "one call",
        "two calls",
        "two turns",
        "shell move",
        "through a temp folder",
        "then replaced",
        "quoted elsewhere, then replaced",
        "replaced, then the copy edited",
        "through another file",
    ],
)
def test_hand_written_text_the_chat_took_out_of_its_file_is_put_back(chat, by_hand, calls):
    workdir, history = chat
    (workdir / "unsloth-tmp").mkdir(exist_ok = True)
    (workdir / "draft.md").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("draft.md", "original", "one")
    _edit("plain.md", "", "the model's\n")
    (workdir / "draft.md").write_text(by_hand, encoding = "utf-8")
    for turn, command in calls:
        file_history.set_turn("chat-1", turn)
        _terminal(command)

    report = _rewind(history, ["u1", "u2", "u3"])
    assert (workdir / "draft.md").read_text(encoding = "utf-8") == by_hand
    assert report.conflicts == [] and report.deleted == ["final.md", "plain.md"]


def test_a_capped_walk_stores_at_most_one_byte_budget(chat, monkeypatch):
    workdir, history = chat
    (workdir / "src").mkdir()
    for name in ("top.bin", "src/deep.bin"):
        (workdir / name).write_bytes(b"0")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    monkeypatch.setattr(tools, "_MAX_HISTORY_DIRS", 1)
    monkeypatch.setattr(file_history, "CALL_BUDGET_BYTES", 1500)
    code = "for c, n in ('t', 'top.bin'), ('d', 'src/deep.bin'): open(n, 'w').write(c * 1000)"
    execute_tool("python", {"code": code}, session_id = "s")
    stored = history._db.execute("SELECT COUNT(*) FROM blobs WHERE size=1000").fetchone()[0]
    assert stored == 1


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_files_the_chat_made_before_the_hand_edit_or_without_one_are_removed(chat):
    workdir, history = chat
    (workdir / "unsloth-tmp").mkdir(exist_ok = True)
    (workdir / "draft.md").write_text("original\n", encoding = "utf-8")
    (workdir / "log.md").write_text("log\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("draft.md", "original", "one")
    _edit("log.md", "log", "model log")
    _terminal("cp draft.md copy.md")
    _terminal("mv draft.md unsloth-tmp/")
    (workdir / "log.md").write_text("by hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _terminal("mv log.md unsloth-tmp/")

    report = _rewind(history, ["u1", "u2"])
    assert report.deleted == ["copy.md"] and report.recreated == ["draft.md", "log.md"]
    assert (workdir / "draft.md").read_text(encoding = "utf-8") == "original\n"
    assert (workdir / "log.md").read_text(encoding = "utf-8") == "by hand\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_an_upload_while_a_capped_walk_catches_up_is_never_undone(chat, monkeypatch):
    workdir, history = chat
    (workdir / "src").mkdir()
    (workdir / "unsloth-tmp").mkdir(exist_ok = True)
    (workdir / "report.txt").write_text("old\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    monkeypatch.setattr(tools, "_MAX_HISTORY_DIRS", 1)
    probe = file_history._probe

    def probe_after_an_upload(path, rels):
        if not (workdir / "report.txt").exists():
            tools.save_sandbox_upload("s", "report.txt", [b"mine\n"])
        return probe(path, rels)

    monkeypatch.setattr(file_history, "_probe", probe_after_an_upload)
    _terminal("mv report.txt unsloth-tmp/")
    assert (workdir / "report.txt").read_text(encoding = "utf-8") == "mine\n"

    report = _rewind(history, ["u1"])
    assert "report.txt" in report.conflicts
    assert (workdir / "report.txt").read_text(encoding = "utf-8") == "mine\n"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_text_from_a_chat_deleted_since_is_put_back(chat):
    workdir, history = chat
    (workdir / "unsloth-tmp").mkdir(exist_ok = True)
    (workdir / "draft.md").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("draft.md", "original", "one")
    _write_as("another chat", workdir / "draft.md", "original\n")
    file_history.set_turn("chat-1", "u2")
    _terminal("cp draft.md final.md")
    _terminal("mv draft.md unsloth-tmp/")
    history.delete_chat("chat-2")

    report = _rewind(history, ["u1", "u2"])
    assert report.recreated == ["draft.md"] and report.deleted == ["final.md"]
    assert (workdir / "draft.md").read_text(encoding = "utf-8") == "original\n"


@pytest.mark.parametrize("by_hand", ["original\n", "mine\n"])
def test_redoing_an_edit_undone_by_hand_does_not_keep_unrelated_files(chat, by_hand):
    workdir, history = chat
    (workdir / "notes.md").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "original", "one")
    (workdir / "notes.md").write_text(by_hand, encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("notes.md", by_hand.strip(), "one")
    _edit("other.md", "", "unrelated\n")

    report = _rewind(history, ["u1", "u2"])
    assert report.restored == ["notes.md"] and report.deleted == ["other.md"]
    assert (workdir / "notes.md").read_text(encoding = "utf-8") == by_hand


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_text_no_version_can_give_back_is_kept_where_the_chat_may_have_put_it(chat):
    workdir, history = chat
    draft = workdir / "draft.md"
    draft.write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("draft.md", "original", "one")
    _edit("before.md", "", "x\n")
    draft.write_text("one\nfirst note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _terminal("cp draft.md moved.md; echo one > draft.md")
    draft.write_text("one\nsecond note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u3")
    _edit("draft.md", "second note", "gone")

    report = _rewind(history, ["u1", "u2", "u3"])
    assert draft.read_text(encoding = "utf-8") == "one\nsecond note\n"
    assert (workdir / "moved.md").read_text(encoding = "utf-8") == "one\nfirst note\n"
    assert report.conflicts == ["moved.md"] and report.deleted == ["before.md"]


def test_going_back_never_takes_out_a_note_that_is_still_there(chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "one\n")
    notes.write_text("one\nnote A\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("notes.md", "note A", "mine")
    notes.write_text("one\nmine\nnote B\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u3")
    _edit("notes.md", "note B", "note A")

    assert _rewind(history, ["u1", "u2", "u3"]).conflicts == ["notes.md"]
    assert notes.read_text(encoding = "utf-8") == "one\nmine\nnote A\n"


def test_text_typed_into_a_file_the_chat_made_and_removed_is_put_back(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("made.md", "", "one\n")
    (workdir / "made.md").write_text("one\nby hand\n", encoding = "utf-8")
    execute_tool("python", {"code": "import os; os.rename('made.md', 'b.md')"}, session_id = "s")

    report = _rewind(history, ["u1"])
    assert report.recreated == ["made.md"] and report.deleted == ["b.md"]
    assert (workdir / "made.md").read_text(encoding = "utf-8") == "one\nby hand\n"


def test_a_file_holding_what_another_one_lost_is_left_alone(chat):
    workdir, history = chat
    a, b = workdir / "a.md", workdir / "b.md"
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "a\n")
    _edit("b.md", "", "b\n")
    a.write_text("a\nnote A\nnote A\n", encoding = "utf-8")
    b.write_text("b\nnote B\n", encoding = "utf-8")
    move = "open('b.md', 'w').write(open('a.md').read()); open('a.md', 'w').write('stub\\n')"
    execute_tool("python", {"code": move}, session_id = "s")
    a.write_text("stub\nmore\n", encoding = "utf-8")

    assert _rewind(history, ["u1"]).conflicts == ["a.md", "b.md"]
    assert b.read_text(encoding = "utf-8") == "a\nnote A\nnote A\n"


def test_a_copy_stays_while_the_text_cannot_go_back_into_its_own_file(chat, monkeypatch):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "one\n")
    (workdir / "notes.md").write_text("one\nby hand\n", encoding = "utf-8")
    move = "open('copy.md', 'w').write(open('notes.md').read()); open('notes.md', 'w').write('stub\\n')"
    execute_tool("python", {"code": move}, session_id = "s")
    write = file_history._safe_write

    def locked(root, rel, *args):
        if rel == "notes.md":
            raise PermissionError("in use")
        return write(root, rel, *args)

    monkeypatch.setattr(file_history, "_safe_write", locked)
    report = _rewind(history, ["u1"])
    assert len(report.errors) == 1 and report.conflicts == ["copy.md"] and not report.deleted
    assert (workdir / "copy.md").read_text(encoding = "utf-8") == "one\nby hand\n"

    monkeypatch.setattr(file_history, "_safe_write", write)
    report = _rewind(history, ["u1"])
    assert report.restored == ["notes.md"] and report.deleted == ["copy.md"]


def test_a_note_its_author_took_out_again_does_not_keep_other_files(chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "one\n")
    notes.write_text("one\nby hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("notes.md", "one", "two")
    _edit("unrelated.md", "", "x\n")
    notes.write_text("two\n", encoding = "utf-8")

    report = _rewind(history, ["u1", "u2"], dry_run = True)
    assert report.conflicts == ["notes.md"] and report.deleted == ["unrelated.md"]
    file_history.set_turn("chat-1", "u3")
    _edit("notes.md", "two", "three")
    report = _rewind(history, ["u1", "u2", "u3"])
    assert report.conflicts == [] and report.deleted == ["unrelated.md"]
    assert notes.read_text(encoding = "utf-8") == "two\n"


def test_the_original_text_is_kept_when_a_newer_one_goes_back_in_its_place(chat):
    workdir, history = chat
    draft = workdir / "draft.md"
    draft.write_text("first note\n", encoding = "utf-8")
    move = lambda to: execute_tool(
        "python", {"code": f"import os; os.rename('draft.md', {to!r})"}, session_id = "s"
    )
    file_history.set_turn("chat-1", "u1")
    move("first.md")
    _edit("other.md", "", "x\n")
    draft.write_text("second note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    move("second.md")

    report = _rewind(history, ["u1", "u2"])
    assert report.recreated == ["draft.md"] and report.deleted == ["other.md", "second.md"]
    assert report.conflicts == ["first.md"]
    assert draft.read_text(encoding = "utf-8") == "second note\n"
    assert (workdir / "first.md").read_text(encoding = "utf-8") == "first note\n"


def test_a_draft_moved_over_another_file_comes_back_before_that_file_changes(chat):
    workdir, history = chat
    draft, notes = workdir / "draft.md", workdir / "notes.md"
    draft.write_text("my only note\n", encoding = "utf-8")
    notes.write_text("original\n", encoding = "utf-8")
    run = lambda code: execute_tool("python", {"code": f"import os; {code}"}, session_id = "s")
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "original", "one")
    notes.write_text("one\nfirst note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    run("open('notes.md', 'w').write('stub\\n')")
    notes.write_text("stub\nsecond note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u3")
    run("os.replace('draft.md', 'notes.md')")

    _rewind(history, ["u1", "u2", "u3"])
    assert draft.read_text(encoding = "utf-8") == "my only note\n"


@pytest.mark.parametrize("name", ["config", "Config"])
def test_a_folder_the_chat_replaced_with_a_file_comes_back(chat, monkeypatch, name):
    workdir, history = chat
    (workdir / "config").mkdir()
    (workdir / "config" / "settings.json").write_text("{}\n", encoding = "utf-8")
    code = f"import os; os.remove('config/settings.json'); os.rmdir('config'); open({name!r}, 'w').write('x')"
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    execute_tool("python", {"code": code}, session_id = "s")
    write = file_history._safe_write

    def onto_a_free_name(*args):
        assert not (workdir / name).is_file()
        write(*args)

    monkeypatch.setattr(file_history, "_safe_write", onto_a_free_name)
    report = _rewind(history, ["u1"])
    assert report.errors == [] and report.recreated == ["config/settings.json"]
    assert (workdir / "config" / "settings.json").read_text(encoding = "utf-8") == "{}\n"


def test_a_file_that_replaced_a_folder_comes_back_on_undo(chat):
    workdir, history = chat
    (workdir / "config" / "deep").mkdir(parents = True)
    (workdir / "config" / "s.json").write_text("{}\n", encoding = "utf-8")
    (workdir / "config" / "deep" / "t.json").write_text("[]\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = "import shutil; shutil.rmtree('config'); open('config', 'w').write('new')"
    execute_tool("python", {"code": code}, session_id = "s")

    report = _rewind(history, ["u1"])
    undo = _rewind(history, [report.undo_turn_id])
    assert undo.errors == [] and undo.conflicts == []
    assert (workdir / "config").read_text(encoding = "utf-8") == "new"
    again = _rewind(history, [undo.undo_turn_id])
    assert again.errors == [] and again.conflicts == []
    assert (workdir / "config" / "deep" / "t.json").read_text(encoding = "utf-8") == "[]\n"


@pytest.mark.parametrize("inside", ["", "open('config/a/b.txt', 'w').write('two')"])
def test_a_file_the_chat_replaced_with_a_folder_comes_back(chat, inside):
    workdir, history = chat
    (workdir / "config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = f"import os; os.remove('config'); os.makedirs('config/a'); {inside}"
    execute_tool("python", {"code": code}, session_id = "s")

    preview = _rewind(history, ["u1"], dry_run = True)
    report = _rewind(history, ["u1"])
    assert report.errors == [] and report.conflicts == [] and report.recreated == ["config"]
    assert preview.recreated == report.recreated and preview.deleted == report.deleted
    assert (workdir / "config").read_text(encoding = "utf-8") == "mine\n"


@pytest.mark.parametrize("damaged", [False, True])
def test_a_folder_that_has_to_stay_keeps_all_its_files(chat, damaged):
    workdir, history = chat
    (workdir / "config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = (
        "import os; os.remove('config'); os.mkdir('config'); open('config/b.txt', 'w').write('two')"
    )
    execute_tool("python", {"code": code}, session_id = "s")
    if damaged:
        for blob in Path(history.objects).glob("??/*"):
            blob.write_bytes(b"R" + b"garbage")
    else:
        (workdir / "config" / "by-hand.txt").write_text("mine too\n", encoding = "utf-8")

    report = _rewind(history, ["u1"])
    assert report.conflicts == ["a.md", "config", "config/b.txt"] and report.errors == []
    assert (workdir / "config" / "b.txt").read_text(encoding = "utf-8") == "two"


@pytest.mark.skipif(os.name != "posix", reason = "uses a symlink")
def test_a_folder_whose_file_became_a_link_keeps_its_other_files(chat, tmp_path):
    workdir, history = chat
    (workdir / "config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = (
        "import os; os.remove('config'); os.mkdir('config');"
        " open('config/a.txt', 'w').write('one'); open('config/b.txt', 'w').write('two')"
    )
    execute_tool("python", {"code": code}, session_id = "s")
    outside = tmp_path / "outside.txt"
    outside.write_text("theirs\n", encoding = "utf-8")
    (workdir / "config" / "b.txt").unlink()
    (workdir / "config" / "b.txt").symlink_to(outside)

    report = _rewind(history, ["u1"])
    assert "config" in report.conflicts and report.errors == []
    assert (workdir / "config" / "a.txt").read_text(encoding = "utf-8") == "one"
    assert (workdir / "config" / "b.txt").is_symlink()
    assert outside.read_text(encoding = "utf-8") == "theirs\n"


def _config_became_a_folder(workdir, *files):
    (workdir / "config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = "import os; os.remove('config'); os.makedirs('config/sub')"
    code += "".join(f"; open('config/{name}', 'w').write('two')" for name in files)
    execute_tool("python", {"code": code}, session_id = "s")


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason = "needs folder permissions that bind"
)
@pytest.mark.parametrize("mode", [0o000, 0o555])
def test_a_folder_with_a_closed_subfolder_keeps_all_its_files(chat, mode):
    workdir, history = chat
    _config_became_a_folder(workdir, "b.txt", "sub/c.txt")
    closed = workdir / "config" / "sub"
    if mode == 0:
        (closed / "c.txt").unlink()
        (closed / "by-hand.txt").write_text("mine too\n", encoding = "utf-8")
    closed.chmod(mode)
    try:
        report = _rewind(history, ["u1"])
    finally:
        closed.chmod(0o755)
    assert "config" in report.conflicts and report.errors == []
    assert (workdir / "config" / "b.txt").read_text(encoding = "utf-8") == "two"


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason = "needs folder permissions that bind"
)
def test_a_folder_whose_place_cannot_be_written_keeps_its_files(chat):
    workdir, history = chat
    _config_became_a_folder(workdir, "b.txt")
    workdir.chmod(0o555)
    try:
        report = _rewind(history, ["u1"])
    finally:
        workdir.chmod(0o755)
    assert "config" in report.conflicts
    assert (workdir / "config" / "b.txt").read_text(encoding = "utf-8") == "two"


@pytest.mark.parametrize("linked", [False, True])
def test_a_file_spelled_in_another_case_keeps_the_folder(chat, linked):
    workdir, history = chat
    _config_became_a_folder(workdir, "b.txt")
    by_hand = workdir / "config" / "B.txt"
    if by_hand.exists():
        pytest.skip("this file system ignores case")
    if linked:
        by_hand.symlink_to("b.txt")
    else:
        by_hand.write_text("mine too\n", encoding = "utf-8")

    report = _rewind(history, ["u1"])
    assert "config" in report.conflicts and report.errors == []
    assert (workdir / "config" / "b.txt").read_text(encoding = "utf-8") == "two"
    assert by_hand.read_text(encoding = "utf-8") == ("two" if linked else "mine too\n")


def test_a_folder_listed_in_another_case_can_go(chat):
    workdir, history = chat
    (workdir / "Config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = (
        "import os; os.remove('Config'); os.mkdir('config'); open('config/b.txt', 'w').write('two')"
    )
    execute_tool("python", {"code": code}, session_id = "s")
    if not (workdir / "Config").exists():
        # Stands in for a file system that ignores case: both spellings lead to one file.
        (workdir / "Config").mkdir()
        os.link(workdir / "config" / "b.txt", workdir / "Config" / "b.txt")
        [blob] = history._db.execute(
            "SELECT before_blob FROM file_versions WHERE rel_path='Config'"
        ).fetchone()
        leaving = {"config/b.txt": ["config/b.txt"]}
        assert not history._folder_stays(str(workdir), "Config", ("blob", blob), leaving)
        return

    report = _rewind(history, ["u1"])
    assert report.errors == [] and report.conflicts == []
    assert (workdir / "Config").read_text(encoding = "utf-8") == "mine\n"


def _junction(monkeypatch, link, target):
    """A real junction on Windows; elsewhere a link that looks like one to lstat and islink."""
    if os.name == "nt":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(target)], check = True)
        return
    link.symlink_to(target, target_is_directory = True)
    lstat, islink = os.lstat, os.path.islink

    def fake_lstat(path, **kwargs):
        if str(path) != str(link):
            return lstat(path, **kwargs)
        return SimpleNamespace(st_mode = stat.S_IFDIR | 0o777, st_file_attributes = 0x400)

    monkeypatch.setattr(file_history, "DIR_FD_WALK", False)
    monkeypatch.setattr(os, "lstat", fake_lstat)
    monkeypatch.setattr(os.path, "islink", lambda path: str(path) != str(link) and islink(path))


@pytest.mark.parametrize("name", ["config", "config/linked"])
def test_a_folder_with_a_junction_is_left_alone(chat, monkeypatch, tmp_path, name):
    workdir, history = chat
    (workdir / "config").write_text("mine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    code = (
        "import os; os.remove('config'); os.mkdir('config'); open('config/b.txt', 'w').write('two')"
    )
    execute_tool("python", {"code": code}, session_id = "s")
    outside = tmp_path / "outside"
    (outside / "empty").mkdir(parents = True)
    if name == "config":
        (workdir / "config" / "b.txt").unlink()
        (workdir / "config").rmdir()
    _junction(monkeypatch, workdir / name, outside)

    report = _rewind(history, ["u1"])
    assert "config" in report.conflicts and report.errors == []
    assert (outside / "empty").is_dir()
    if name != "config":
        assert (workdir / "config" / "b.txt").read_text(encoding = "utf-8") == "two"


def test_removing_an_empty_folder_never_enters_a_junction(monkeypatch, tmp_path):
    (tmp_path / "outside" / "empty").mkdir(parents = True)
    _junction(monkeypatch, tmp_path / "config", tmp_path / "outside")
    with pytest.raises(OSError, match = "no longer a plain folder"):
        file_history._remove_empty_folder(str(tmp_path / "config"), None)
    assert (tmp_path / "outside" / "empty").is_dir()


def test_an_original_line_moved_out_of_a_skipped_file_is_kept(chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    notes.write_text("original\nkeep\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "keep", "kept")
    notes.write_text("original\nkept\nby hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("moved.md", "", "original\n")
    _edit("other.md", "", "x\n")
    _edit("notes.md", "original\n", "")

    report = _rewind(history, ["u1", "u2"])
    assert report.conflicts == ["moved.md", "notes.md"] and report.deleted == ["other.md"]
    assert (workdir / "moved.md").read_text(encoding = "utf-8") == "original\n"


@pytest.mark.parametrize("old, new", [("Readme.md", "README.md"), ("README.md", "Readme.md")])
def test_a_respelled_name_is_removed_before_the_old_one_comes_back(chat, monkeypatch, old, new):
    workdir, history = chat
    (workdir / old).write_text("text\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "", "x\n")
    execute_tool("python", {"code": f"import os; os.rename({old!r}, {new!r})"}, session_id = "s")
    steps = []
    for name in ("_safe_write", "_safe_unlink"):
        real = getattr(file_history, name)
        monkeypatch.setattr(
            file_history,
            name,
            lambda root, rel, *args, real = real: (steps.append(rel), real(root, rel, *args)),
        )
    _rewind(history, ["u1"])
    assert steps.index(new) < steps.index(old)
    assert (workdir / old).read_text(encoding = "utf-8") == "text\n"


def test_nothing_is_touched_when_a_file_and_a_folder_swapped_places(chat):
    workdir, history = chat
    (workdir / "a.md").write_text("my note\n", encoding = "utf-8")
    (workdir / "c").write_text("c\n", encoding = "utf-8")
    run = lambda code: execute_tool("python", {"code": f"import os; {code}"}, session_id = "s")
    file_history.set_turn("chat-1", "u1")
    _edit("c", "c", "one")
    (workdir / "c").write_text("one\nby hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    run("os.remove('c'); os.mkdir('c'); open('c/child.md', 'w').write('two\\n')")
    (workdir / "c" / "child.md").write_text("two\nby hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u3")
    run("os.remove('c/child.md'); os.rmdir('c'); os.rename('a.md', 'c')")

    report = _rewind(history, ["u1", "u2", "u3"])
    assert report.conflicts == ["a.md", "c"] and not (report.errors or report.undo_turn_id)
    assert (workdir / "c").read_text(encoding = "utf-8") == "my note\n"


def test_a_file_deleted_by_hand_and_made_again_is_left_alone(chat):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "one\n")
    (workdir / "notes.md").unlink()
    file_history.set_turn("chat-1", "u2")
    _edit("notes.md", "", "two\n")
    assert _rewind(history, ["u1", "u2"]).conflicts == ["notes.md"]


def test_text_moved_out_of_a_file_the_user_changed_last_is_kept(chat):
    workdir, history = chat
    notes = workdir / "notes.md"
    notes.write_text("original\nkeep\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("moved.md", "", "original\n")
    _edit("other.md", "", "keep\nx\n")
    _edit("notes.md", "original\n", "")
    notes.write_text("keep\nby hand\n", encoding = "utf-8")

    report = _rewind(history, ["u1"])
    assert report.conflicts == ["moved.md", "notes.md"] and report.deleted == ["other.md"]
    assert (workdir / "moved.md").read_text(encoding = "utf-8") == "original\n"


def test_a_note_replaced_in_a_file_once_too_large_to_store_is_put_back(chat, monkeypatch):
    workdir, history = chat
    data = workdir / "data.csv"
    data.write_text("o" * 50, encoding = "utf-8")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 20)
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('data.csv', 'w').write('short\\n')"}, session_id = "s")
    data.write_text("short\nby hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    execute_tool("python", {"code": "open('data.csv', 'w').write('gone\\n')"}, session_id = "s")

    assert _rewind(history, ["u1", "u2"]).restored == ["data.csv"]
    assert data.read_text(encoding = "utf-8") == "short\nby hand\n"
    assert _rewind(history, ["u1"]).untracked == ["data.csv"]


def test_a_file_kept_for_one_line_does_not_keep_others_whose_text_comes_back(chat):
    workdir, history = chat
    source, a, c = (workdir / name for name in ("source.md", "a.md", "c.md"))
    source.write_text("moved line\n", encoding = "utf-8")
    a.write_text("shared\n", encoding = "utf-8")
    c.write_text("shared\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.md", "shared", "moved line")
    _edit("b.md", "", "shared\n")
    _edit("c.md", "shared", "gone")
    _edit("source.md", "moved line", "stub")
    source.write_text("by hand\n", encoding = "utf-8")

    report = _rewind(history, ["u1"])
    assert report.conflicts == ["a.md", "source.md"] and report.deleted == ["b.md"]
    assert c.read_text(encoding = "utf-8") == "shared\n"


def test_a_preview_that_writes_nothing_reads_no_stored_text(chat, monkeypatch):
    workdir, history = chat
    notes = workdir / "notes.md"
    file_history.set_turn("chat-1", "u1")
    _edit("notes.md", "", "one\n")
    notes.write_text("one\nby hand\n", encoding = "utf-8")
    monkeypatch.setattr(history, "_get_blob", lambda digest: pytest.fail("read a stored file"))
    assert _rewind(history, ["u1"], dry_run = True).conflicts == ["notes.md"]


@pytest.mark.parametrize("made_by_the_chat", [True, False])
def test_an_old_spelling_is_not_written_over_the_kept_new_one(chat, made_by_the_chat):
    workdir, history = chat
    if not made_by_the_chat:
        (workdir / "Readme.md").write_text("one\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("other.md", "", "x\n")
    if made_by_the_chat:
        _edit("Readme.md", "", "one\n")
        (workdir / "Readme.md").write_text("one\nfirst\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    code = "import os; os.rename('Readme.md', 'README.md')"
    execute_tool("python", {"code": code}, session_id = "s")
    with open(workdir / "README.md", "a", encoding = "utf-8") as fh:
        fh.write("latest\n")
    text = (workdir / "README.md").read_text(encoding = "utf-8")

    report = _rewind(history, ["u1", "u2"])
    skipped = ["README.md"] if made_by_the_chat else ["README.md", "Readme.md"]
    assert report.conflicts == skipped and report.deleted == ["other.md"]
    assert [p.name for p in workdir.glob("*.md")] == ["README.md"]
    assert (workdir / "README.md").read_text(encoding = "utf-8") == text


def test_a_file_grown_too_large_to_restore_does_not_count_as_a_copy(chat, monkeypatch):
    workdir, history = chat
    for name in ("a.md", "c.md"):
        (workdir / name).write_text("only note\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("c.md", "only note", "one")
    (workdir / "c.md").write_text("by hand\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("c.md", "by hand", "two")
    _edit("b.md", "", "only note\n")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 20)
    execute_tool("python", {"code": "open('a.md', 'w').write('m' * 30)"}, session_id = "s")

    report = _rewind(history, ["u1", "u2"])
    assert report.untracked == ["a.md"] and report.conflicts == ["b.md"]
    assert (workdir / "b.md").read_text(encoding = "utf-8") == "only note\n"
    assert (workdir / "c.md").read_text(encoding = "utf-8") == "by hand\n"


def test_a_note_replacing_a_file_too_large_to_store_is_kept_where_the_chat_moved_it(
    chat, monkeypatch
):
    workdir, history = chat
    data = workdir / "data.csv"
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 20)
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('data.csv', 'w').write('m' * 30)"}, session_id = "s")
    data.write_text("by hand\n", encoding = "utf-8")
    execute_tool("python", {"code": "import os; os.rename('data.csv', 'b.md')"}, session_id = "s")

    assert _rewind(history, ["u1"]).conflicts == ["b.md"]
    assert (workdir / "b.md").read_text(encoding = "utf-8") == "by hand\n"


def test_two_spellings_of_one_file_are_not_both_put_back(chat):
    workdir, history = chat
    old, new = workdir / "Readme.md", workdir / "README.md"
    file_history.set_turn("chat-1", "u1")
    _edit("Readme.md", "", "one\n")
    old.write_text("note A\n", encoding = "utf-8")
    code = "import os, shutil; shutil.copy('Readme.md', 'copy.md'); os.rename('Readme.md', 'README.md')"
    execute_tool("python", {"code": code}, session_id = "s")
    new.write_text("note B\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("README.md", "note B", "two")

    _rewind(history, ["u1", "u2"])
    assert len([p for p in workdir.glob("*.md") if p.name.lower() == "readme.md"]) == 1
    left = [p.read_text(encoding = "utf-8") for p in workdir.glob("*.md")]
    assert "note A\n" in left


def test_a_long_chain_of_moved_text_is_left_alone_quickly(chat, monkeypatch):
    workdir, history = chat
    names = [f"f{i:02}.md" for i in range(40)]
    for name in names:
        (workdir / name).write_text(f"text of {name}\n", encoding = "utf-8")
    code = (
        "import os; n = sorted(f for f in os.listdir('.') if f.endswith('.md'));"
        "t = [open(f).read() for f in n]; [open(f, 'w').write(x) for f, x in zip(n, t[-1:] + t)]"
    )
    file_history.set_turn("chat-1", "u1")
    _edit("other.md", "", "x\n")
    (workdir / "other.md").unlink()
    execute_tool("python", {"code": code}, session_id = "s")
    (workdir / names[0]).write_text("by hand\n", encoding = "utf-8")
    before = {name: (workdir / name).read_text(encoding = "utf-8") for name in names}
    reads, get_blob = [], history._get_blob
    monkeypatch.setattr(
        history, "_get_blob", lambda digest: reads.append(digest) or get_blob(digest)
    )

    assert _rewind(history, ["u1"]).conflicts == names
    assert {name: (workdir / name).read_text(encoding = "utf-8") for name in names} == before
    assert len(reads) < 40 * len(names)


def test_a_file_is_not_put_back_over_another_spelling_the_user_made(chat):
    workdir, history = chat
    (workdir / "notes.md").write_text("original\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("other.md", "", "x\n")
    execute_tool("python", {"code": "import os; os.remove('notes.md')"}, session_id = "s")
    (workdir / "Notes.md").write_text("by hand\n", encoding = "utf-8")

    report = _rewind(history, ["u1"])
    assert report.conflicts == ["notes.md"] and report.deleted == ["other.md"]
    assert [p.name for p in workdir.glob("*.md")] == ["Notes.md"]
    assert (workdir / "Notes.md").read_text(encoding = "utf-8") == "by hand\n"


def test_a_stored_page_version_is_read_only_from_its_own_folder(chat, tmp_path):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("page.html", "", "<p>one</p>\n")
    _edit("page.html", "one", "two")
    digest = hashlib.sha256(b"<p>one</p>\n").hexdigest()
    assert history.read_version(str(workdir), "page.html", digest) == b"<p>one</p>\n"
    assert history.read_version(str(tmp_path), "page.html", digest) is None


def _use_zlib(monkeypatch, compress):
    monkeypatch.setattr(file_history, "_zstd", None, raising = False)
    monkeypatch.setattr(
        file_history,
        "zlib",
        SimpleNamespace(compress = compress, decompress = zlib.decompress, error = zlib.error),
    )


def _compress_calls(monkeypatch):
    calls = []
    compress = zlib.compress

    def spy(data, level = -1):
        calls.append((threading.get_ident(), len(data)))
        return compress(data, level)

    _use_zlib(monkeypatch, spy)
    return calls


@pytest.fixture
def first_call(tmp_path):
    def run(files, history = None):
        workdir = tmp_path / "project"
        workdir.mkdir(exist_ok = True)
        for name, data in files.items():
            (workdir / name).write_bytes(data)
        snap = {name: file_history._probe(str(workdir), [name])[name] for name in files}
        history = history or file_history.FileHistory(str(tmp_path / "project_history"))
        history.begin("chat-1", str(workdir), "u1", snap)
        return history

    return run


def test_a_regenerated_page_keeps_its_version_beyond_the_card_limit(first_call, tmp_path):
    files = {f"detail{i}.html": b"x" for i in range(25)}
    files["report.html"] = b"new"
    history = first_call(files)
    workdir = str(tmp_path / "project")
    result = tools._created_file_sentinels(workdir, {"report.html": (0, 3, None)})
    rows = json.loads(result.partition("__FILES__:")[2])
    assert len(rows) == 25 and all(row["name"] != "report.html" for row in rows)
    digest = rows[0]["otherPages"]["report.html"]
    assert history.read_version(workdir, "report.html", digest) == b"new"


def _states(history):
    return {
        rel: (kind, blob)
        for rel, kind, blob in history._db.execute("SELECT rel_path, kind, blob FROM workdir_state")
    }


@pytest.mark.parametrize("size, calls", [(1000, 1), (64 << 10, 1), ((64 << 10) + 1, 2)])
def test_a_file_the_probe_read_whole_is_compressed_once(first_call, monkeypatch, size, calls):
    seen = _compress_calls(monkeypatch)
    data = (b"some text\n" * size)[:size]
    history = first_call({"a.txt": data})
    assert len(seen) == calls
    digest = _states(history)["a.txt"][1]
    assert Path(history._blob_path(digest)).read_bytes() == b"Z" + zlib.compress(data, 1)
    assert history._get_blob(digest) == data


def _many_files(count = 300):
    return {
        f"f{i:03}.txt": os.urandom(5000)
        if i % 50 == 7
        else f"text of {i - (i % 10 == 9)}\n".encode() * 300
        for i in range(count)
    }


def test_many_files_are_compressed_beside_the_calling_thread(first_call, monkeypatch):
    monkeypatch.setattr(file_history.os, "cpu_count", lambda: 4)
    seen = _compress_calls(monkeypatch)
    files = _many_files()
    history = first_call(files)
    assert {thread for thread, _ in seen} - {threading.get_ident()}
    states = _states(history)
    assert list(states) == list(files)
    for name, data in files.items():
        assert states[name] == ("blob", hashlib.sha256(data).hexdigest())
        assert history._get_blob(states[name][1]) == data
    stored = {
        digest: size for digest, size in history._db.execute("SELECT hash, stored FROM blobs")
    }
    on_disk = {
        blob.parent.name + blob.name: blob.stat().st_size
        for blob in Path(history.objects).glob("??/*")
    }
    assert stored == on_disk and history._added == sum(stored.values())
    assert not os.listdir(os.path.join(history.objects, "tmp"))


def test_the_budget_goes_to_the_same_files_in_the_order_of_the_walk(first_call, monkeypatch):
    files = _many_files()
    left, kinds = 1_000_000, {}
    for name, data in files.items():
        kinds[name] = "blob" if left >= len(data) else "untracked"
        left -= len(data) if kinds[name] == "blob" else 0
    assert set(kinds.values()) == {"blob", "untracked"}
    monkeypatch.setattr(file_history, "BASELINE_BUDGET_BYTES", 1_000_000)
    assert {name: kind for name, (kind, _) in _states(first_call(files)).items()} == kinds


def test_few_files_start_no_thread(first_call, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a pool was started")

    monkeypatch.setattr(file_history, "ThreadPoolExecutor", refuse, raising = False)
    small = {f"f{i}.txt": b"x%d\n" % i * 50 for i in range(20)}
    assert [kind for kind, _ in _states(first_call(small)).values()] == ["blob"] * 20
    other = file_history.FileHistory(str(tmp_path / "other"))
    first_call({"large.txt": b"line\n" * 800_000}, other)
    assert _states(other)["large.txt"][0] == "blob"


def test_many_files_are_recorded_when_no_thread_can_start(first_call, monkeypatch):
    class NoThreads:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, *args):
            raise RuntimeError("can't start new thread")

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(file_history, "ThreadPoolExecutor", NoThreads, raising = False)
    files = _many_files()
    states = _states(first_call(files))
    assert states == {
        name: ("blob", hashlib.sha256(data).hexdigest()) for name, data in files.items()
    }


def test_a_failure_while_packing_reaches_the_caller_and_leaves_no_rows(first_call, monkeypatch):
    def fail(data, level = -1):
        raise MemoryError("no room")

    history = first_call({"start.txt": b"start\n"})
    before = _states(history)
    _use_zlib(monkeypatch, fail)
    with pytest.raises(MemoryError, match = "no room"):
        first_call(_many_files(), history)
    monkeypatch.undo()
    assert _states(history) == before
    first_call(_many_files(), history)
    assert len(_states(history)) == 301


def test_zstd_objects_are_not_shared_between_threads(tmp_path, monkeypatch):
    class OneThread:
        def __init__(self, level = None):
            self.owner = None

        def _own(self, data):
            self.owner = self.owner or threading.get_ident()
            assert self.owner == threading.get_ident(), "used from two threads"
            return data

        def compress(self, data):
            return zlib.compress(self._own(data), 1)

        def decompress(self, data):
            return zlib.decompress(self._own(data))

    fake = SimpleNamespace(ZstdCompressor = OneThread, ZstdDecompressor = OneThread)
    monkeypatch.setitem(sys.modules, "zstandard", fake)
    spec = importlib.util.spec_from_file_location("file_history_with_zstd", file_history.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    def account(name):
        history = module.FileHistory(str(tmp_path / name))
        data = name.encode() * 1000
        return history._get_blob(history._put_blob(data)) == data

    with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second:
        assert first.submit(account, "a").result()
        assert second.submit(account, "b").result()


def _net_answer(
    monkeypatch,
    edits,
    turn_id = None,
    others = False,
):
    from routes import chat_history

    monkeypatch.setattr(chat_history, "get_chat_thread", lambda thread_id: {"id": thread_id})
    monkeypatch.setattr(chat_history, "chat_turn_had_another_reply", lambda *_reply: others)
    request = chat_history.ChatNetChangesRequest(
        edits = [{"turn_id": turn, "path": path} for turn, path in edits],
        latest_reply = turn_id and {"turn_id": turn_id, "ids": ["reply"]},
    )
    return chat_history.get_thread_net_changes("chat-1", request, current_subject = "user")


def _net(monkeypatch, *edits):
    return {change["path"]: change for change in _net_answer(monkeypatch, edits)["files"]}


def _latest(monkeypatch, *edits):
    answer = _net_answer(monkeypatch, edits, edits[-1][0])
    return {change["path"]: change for change in answer["latest"]}


def _drop_oldest(history):
    history._drop_checkpoint(
        history._db.execute("SELECT MIN(id) FROM checkpoints WHERE chat_id='chat-1'").fetchone()[0]
    )


def _turns(path, *steps):
    for number, (old, new) in enumerate(steps, 1):
        file_history.set_turn("chat-1", f"u{number}")
        assert _edit(path, old, new).startswith("Edited"), (old, new)
    return [(f"u{number}", path) for number in range(1, len(steps) + 1)]


@pytest.mark.parametrize(
    "steps",
    [
        [("two", "TWO"), ("TWO", "two")],
        [("two", "TWO"), ("one\nTWO\n", "one\ntwo\n")],
        [("two\nthree", "2\n3"), ("3", "three"), ("2", "two")],
        [("two", "b"), ("b", "c"), ("c", "two")],
        [("one", "1"), ("three", "3"), ("1", "one"), ("3", "three")],
    ],
)
def test_a_file_the_chat_put_back_has_no_net_change(chat, monkeypatch, steps):
    workdir, _history = chat
    (workdir / "a.txt").write_text("one\ntwo\nthree\n", encoding = "utf-8")
    edits = _turns("a.txt", *steps)
    assert _net(monkeypatch, *edits)["a.txt"]["status"] == "unchanged"
    last = _latest(monkeypatch, *edits)["a.txt"]
    assert last["status"] == "modified" and last["added"] and last["removed"]


def test_a_line_changed_twice_shows_its_last_text_and_place(chat, monkeypatch):
    workdir, _history = chat
    lines = [f"line {number}" for number in range(1, 21)]
    (workdir / "a.txt").write_text("\n".join(lines), encoding = "utf-8")
    edits = _turns(
        "a.txt", ("line 9\n", "nine\n"), ("nine", "NINE"), ("line 1\n", "line 0\nline 1\n")
    )
    change = _net(monkeypatch, *edits)["a.txt"]
    assert (change["added"], change["removed"]) == (2, 1)
    assert change["diff"] == (
        "@@ -1,3 +1,4 @@\n+line 0\n line 1\n line 2\n line 3\n"
        "@@ -6,7 +7,7 @@\n line 6\n line 7\n line 8\n-line 9\n+NINE\n line 10\n line 11\n line 12\n"
    )


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_a_command_or_the_user_can_put_an_edited_file_back(chat, monkeypatch):
    workdir, _history = chat
    for name in ("shell.txt", "hand.txt", "gone.txt"):
        (workdir / name).write_text("one\n", encoding = "utf-8")
    names = ("shell.txt", "hand.txt", "gone.txt", "new.txt")
    file_history.set_turn("chat-1", "u1")
    for name in names[:3]:
        _edit(name, "one", "two")
    _edit("new.txt", "", "new\n")
    file_history.set_turn("chat-1", "u2")
    _terminal("printf 'one\\n' > shell.txt")
    execute_tool(
        "python", {"code": "import os; os.remove('gone.txt'); os.remove('new.txt')"}, session_id = "s"
    )
    (workdir / "hand.txt").write_text("one\n", encoding = "utf-8")

    found = _net(monkeypatch, *(("u1", name) for name in names))
    assert {name: found[name]["status"] for name in names} == {
        "shell.txt": "unchanged",
        "hand.txt": "unchanged",
        "gone.txt": "deleted",
        "new.txt": "unchanged",
    }
    assert found["gone.txt"]["diff"] == "@@ -1,1 +0,0 @@\n-one\n"


def test_a_command_between_an_edit_and_its_reverse_stays_visible(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("a c\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "a", "b")
    execute_tool("python", {"code": "open('a.txt', 'w').write('a b\\n')"}, session_id = "s")
    _edit("a.txt", "b", "a")
    change = _net(monkeypatch, ("u1", "a.txt"), ("u1", "a.txt"))["a.txt"]
    assert change["diff"] == "@@ -1,1 +1,1 @@\n-a c\n+a a\n"


def test_edits_by_anyone_else_are_not_shown_as_the_chats(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("one\ntwo\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "one", "1")
    (workdir / "a.txt").write_text("1\ntwo\nmine\n", encoding = "utf-8")
    change = _net(monkeypatch, ("u1", "a.txt"))["a.txt"]
    assert (change["added"], change["removed"]) == (1, 1) and "mine" not in change["diff"]
    file_history.set_turn("chat-1", "u2")
    _edit("a.txt", "two", "2")
    edits = [("u1", "a.txt"), ("u2", "a.txt")]
    assert _net(monkeypatch, *edits) == {}
    (workdir / "a.txt").write_text("one\ntwo\n", encoding = "utf-8")
    assert _net(monkeypatch, *edits)["a.txt"]["status"] == "unchanged"


def test_net_changes_follow_the_file_through_an_abandoned_branch_and_a_rewind(chat, monkeypatch):
    workdir, history = chat
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    _turns("a.txt", ("one", "two"), ("two", "three"))
    file_history.set_turn("chat-1", "u3")
    _edit("a.txt", "three", "four")
    change = _net(monkeypatch, ("u1", "a.txt"), ("u3", "a.txt"))["a.txt"]
    assert change["diff"] == "@@ -1,1 +1,1 @@\n-one\n+four\n"
    assert _rewind(history, ["u2", "u3"]).restored == ["a.txt"]
    assert _net(monkeypatch, ("u1", "a.txt"))["a.txt"]["diff"].endswith("-one\n+two\n")


def test_a_file_history_cannot_answer_for_is_left_out(chat, monkeypatch):
    workdir, history = chat
    for name in ("trimmed.txt", "big.txt", "binary.txt", "damaged.txt"):
        (workdir / name).write_text("one\n", encoding = "utf-8")
    (workdir / "endings.txt").write_bytes(b"one\r\n")
    file_history.set_turn("chat-1", "u1")
    _edit("trimmed.txt", "one", "two")
    _edit("trimmed.txt", "two", "one")
    _drop_oldest(history)
    _edit("damaged.txt", "one", "damaged")
    after = history._load_state(os.path.realpath(workdir))["damaged.txt"].blob
    Path(history._blob_path(after)).write_bytes(b"R")
    _edit("binary.txt", "one", "bin")
    _edit("endings.txt", "one", "two")
    execute_tool(
        "python",
        {
            "code": "open('binary.txt', 'wb').write(b'\\0'); open('endings.txt', 'wb').write(b'one\\n')"
        },
        session_id = "s",
    )
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    _edit("big.txt", "one", "one and a lot more")
    names = ("trimmed.txt", "damaged.txt", "binary.txt", "endings.txt", "big.txt", "../outside.txt")
    net = _net(monkeypatch, ("u1", "trimmed.txt"), *(("u1", name) for name in names))
    assert net == {
        name: {"path": name, "status": "modified", "diff": None}
        for name in ("binary.txt", "endings.txt")
    }


def test_an_unavailable_project_does_not_hide_a_created_file(chat, monkeypatch):
    workdir, _history = chat
    file_history.set_turn("chat-1", "u1")
    assert _edit("new.txt", "", "created").startswith("Created")
    moved = workdir.rename(workdir.with_name("moved"))
    assert _net(monkeypatch, ("u1", "new.txt"))["new.txt"]["status"] == "added"
    moved.rename(workdir)
    (workdir / "new.txt").unlink()
    assert _net(monkeypatch, ("u1", "new.txt"))["new.txt"]["status"] == "unchanged"


def test_unreadable_subfolder_is_not_a_deletion(chat, monkeypatch):
    workdir, _history = chat
    folder = workdir / "notes"
    folder.mkdir()
    file_history.set_turn("chat-1", "u1")
    path = "notes/new.txt"
    assert _edit(path, "", "created").startswith("Created")
    listdir = os.listdir
    parent = str(folder.resolve())

    def denied(directory):
        if directory == parent:
            raise PermissionError(directory)
        return listdir(directory)

    with monkeypatch.context() as patch:
        patch.setattr(os, "listdir", denied)
        assert _net(monkeypatch, ("u1", path))[path]["status"] == "added"
    folder.rename(workdir / "moved")
    assert _net(monkeypatch, ("u1", path))[path]["status"] == "unchanged"
    folder.write_text("replacement", encoding = "utf-8")
    assert _net(monkeypatch, ("u1", path))[path]["status"] == "unchanged"


def test_a_trimmed_edit_is_not_made_up_for_by_a_command_of_its_turn(chat, monkeypatch):
    workdir, history = chat
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "one", "two")
    execute_tool("python", {"code": "open('a.txt', 'w').write('one\\n')"}, session_id = "s")
    assert _net(monkeypatch, ("u1", "a.txt"))["a.txt"]["status"] == "unchanged"
    _drop_oldest(history)
    assert _net(monkeypatch, ("u1", "a.txt")) == {}
    assert _latest(monkeypatch, ("u1", "a.txt")) == {}


def test_an_edit_by_someone_else_to_a_file_too_large_to_record_is_not_shown(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 8)
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "one", "one and a lot more")
    (workdir / "a.txt").write_text("one and a lot more\nmine\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u2")
    _edit("a.txt", "one and a lot more", "x")
    assert _net(monkeypatch, ("u1", "a.txt"), ("u2", "a.txt")) == {}


@pytest.mark.parametrize("how", ["one edit after another", "a later command", "a rewind"])
def test_the_latest_reply_does_not_show_what_was_undone_since(chat, monkeypatch, how):
    workdir, history = chat
    for name in ("a.txt", "b.txt"):
        (workdir / name).write_text("A\n", encoding = "utf-8")
    edits = [*_turns("a.txt", ("A", "B"), ("B", "C")), ("u2", "b.txt")]
    _edit("b.txt", "A", "B")
    if how == "one edit after another":
        _edit("a.txt", "C", "B")
        edits.append(("u2", "a.txt"))
    elif how == "a later command":
        file_history.set_turn("chat-1", "u3")
        execute_tool("python", {"code": "open('a.txt', 'w').write('B\\n')"}, session_id = "s")
    else:
        assert _rewind(history, ["u2"]).restored == ["a.txt", "b.txt"]
    last = _latest(monkeypatch, *edits)
    assert last["a.txt"]["status"] == "unchanged"
    assert last["b.txt"]["status"] == ("unchanged" if how == "a rewind" else "modified")
    assert _net(monkeypatch, *edits)["a.txt"]["diff"].endswith("-A\n+B\n")


def test_a_reply_to_a_prompt_with_others_is_left_out_as_the_history_mixes_them(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("A\n", encoding = "utf-8")
    edits = _turns("a.txt", ("A", "B"), ("B", "C"))
    _edit("a.txt", "C", "D")
    alone = _net_answer(monkeypatch, edits, "u2")
    assert alone["latest"][0]["diff"].endswith("-B\n+D\n")
    mixed = _net_answer(monkeypatch, edits, "u2", others = True)
    assert mixed["latest"] == [] and mixed["files"] == alone["files"]


def test_an_empty_file_is_listed_with_no_lines_to_show_until_it_is_filled(chat, monkeypatch):
    file_history.set_turn("chat-1", "u1")
    execute_tool("python", {"code": "open('b.txt', 'w').close()"}, session_id = "s")
    change = _net(monkeypatch, ("u1", "b.txt"))["b.txt"]
    assert (change["status"], change["diff"]) == ("added", None)
    file_history.set_turn("chat-1", "u2")
    execute_tool("python", {"code": "open('b.txt', 'w').write('one\\n')"}, session_id = "s")
    edits = [("u1", "b.txt"), ("u2", "b.txt")]
    assert _net(monkeypatch, *edits)["b.txt"]["status"] == "added"
    assert _latest(monkeypatch, *edits)["b.txt"]["status"] == "modified"


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
@pytest.mark.parametrize("why", ["too many changes", "binary", "too large to record"])
def test_a_change_with_no_lines_to_show_is_still_listed(chat, monkeypatch, why):
    from core import project_files

    workdir, _history = chat
    (workdir / "a.txt").write_text("".join(f"{n}\n" for n in range(200)), encoding = "utf-8")
    edits = _turns("a.txt", ("100\n", "hundred\n"))
    file_history.set_turn("chat-1", "u2")
    command = "sort -rn -o a.txt a.txt"
    if why == "too many changes":
        monkeypatch.setattr(project_files, "_DIFF_STEPS_MAX", 1000)
    elif why == "binary":
        command = r"printf '\0\1' > a.txt"
    else:
        monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 1000)
        command = "seq 1000 > a.txt"
    tools.execute_tool("terminal", {"command": command}, session_id = "s")
    change = _net(monkeypatch, *edits).get("a.txt")
    if why == "too large to record":
        assert change is None
    else:
        assert (change["status"], change["diff"]) == ("modified", None)


def test_an_undo_that_loses_the_final_newline_is_not_a_list_of_edits(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("one\ntwo\n", encoding = "utf-8")
    edits = _turns("a.txt", ("two\n", "deux\n"), ("deux\n", "two"))
    change = _net(monkeypatch, *edits)["a.txt"]
    assert (change["status"], change["diff"]) == ("modified", None)


@pytest.mark.skipif(os.name != "posix", reason = "uses a POSIX shell")
def test_an_edit_that_restores_what_a_command_changed_is_no_change_of_the_chat(chat, monkeypatch):
    workdir, _history = chat
    (workdir / "a.txt").write_text("A\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    tools.execute_tool("terminal", {"command": "echo B > a.txt"}, session_id = "s")
    file_history.set_turn("chat-1", "u2")
    _edit("a.txt", "B", "A")
    edit = ("u2", "a.txt")
    assert _net(monkeypatch, edit)["a.txt"]["status"] == "unchanged"
    assert _latest(monkeypatch, edit)["a.txt"]["diff"].endswith("-B\n+A\n")


def test_a_file_saved_by_hand_while_a_command_ran_is_not_shown_as_the_chats(chat, monkeypatch):
    from core.inference import tool_tasks

    workdir, _history = chat
    (workdir / ".signal").mkdir()
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "one", "two")
    code = "import os, time\nwhile not os.path.exists('.signal/end'): time.sleep(0.1)"
    execute_tool(
        "python",
        {"code": code, "background": True},
        session_id = "s",
        thread_id = "chat-1",
        timeout = 60,
        background_tasks = True,
    )
    [task] = [t for t in tool_tasks.thread_tasks("chat-1") if t.running()]
    (workdir / "a.txt").write_text("two\nmine\n", encoding = "utf-8")
    (workdir / ".signal" / "end").touch()
    assert task.done.wait(30)
    assert _net(monkeypatch, ("u1", "a.txt")) == {}
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    assert _net(monkeypatch, ("u1", "a.txt"))["a.txt"]["status"] == "unchanged"


def test_a_diff_counts_only_changed_lines_among_many_identical_ones():
    from core.project_files import net_file_diff

    same = ["same"] * 2999
    before, after = (
        "\n".join([first, *same, last]).encode() for first, last in (("a", "b"), ("A", "B"))
    )
    change = net_file_diff("a.txt", before, after)
    assert (change["added"], change["removed"]) == (2, 2)
    assert change["diff"] == (
        "@@ -1,4 +1,4 @@\n-a\n+A\n same\n same\n same\n"
        "@@ -2998,4 +2998,4 @@\n same\n same\n same\n-b\n+B\n"
    )


def test_a_diff_keeps_the_lines_after_a_removed_repeat():
    from core.project_files import net_file_diff
    change = net_file_diff("a.txt", b"b\nb\nb\nb\nc\nd\n", b"b\nb\nb\nc\nd\n")
    assert change["diff"] == "@@ -1,6 +1,5 @@\n b\n b\n b\n-b\n c\n d\n"


def test_a_diff_is_exact_for_many_changes_and_none_when_that_takes_too_long(monkeypatch):
    from core import project_files

    def counts(old, new):
        change = project_files.net_file_diff(
            "a.txt", "\n".join(old).encode(), "\n".join(new).encode()
        )
        return change["diff"] and (change["added"], change["removed"])

    same = ["same"] * 10801
    edited = [f"new {at}" if at % 13 == 0 else line for at, line in enumerate(same)]
    old, new = ([f"{side} {number}" for number in range(5000)] for side in ("old", "new"))
    swapped = [line for pair in zip(old[1::2], old[::2]) for line in pair]
    assert counts(same, edited) == (831, 831)
    monkeypatch.setattr(project_files, "_DIFF_STEPS_MAX", 10_000)
    assert counts(old, new) == (5000, 5000)
    assert counts([], new)[0] == 5000
    assert counts(old, swapped) is None


def test_a_cut_off_diff_still_counts_every_line(monkeypatch):
    from core import project_files

    before, after = (
        b"".join(b"%s %d\n" % (side, at) for at in range(500)) for side in (b"a", b"b")
    )
    whole = project_files.net_file_diff("a.txt", before, after)
    monkeypatch.setattr(project_files, "DIFF_MAX_BYTES", 100)
    cut = project_files.net_file_diff("a.txt", before, after)
    assert (cut["added"], cut["removed"], cut["truncated"]) == (500, 500, True)
    assert whole["diff"].startswith(cut["diff"])

    def limited_rows(*args):
        yield "é" * 49 + "\n"
        yield "é\n"
        pytest.fail("formatted rows beyond the byte limit")

    monkeypatch.setattr(project_files, "_diff_rows", limited_rows)
    added = project_files.net_file_diff("a.txt", None, after)
    assert (added["added"], added["diff"], added["truncated"]) == (500, "é" * 49, True)


def test_a_change_is_compared_once_for_the_same_contents(chat, monkeypatch):
    from core import project_files

    workdir, _history = chat
    monkeypatch.setattr(project_files, "_net_diffs", type(project_files._net_diffs)())
    monkeypatch.setattr(project_files, "_net_diffs_bytes", 0)
    compared = []
    compare = project_files.net_file_diff
    monkeypatch.setattr(
        project_files,
        "net_file_diff",
        lambda path, *contents: compared.append(path) or compare(path, *contents),
    )
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    (workdir / "b.txt").write_text("", encoding = "utf-8")
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "one", "two")
    first = _latest(monkeypatch, ("u1", "a.txt"))["a.txt"]
    first["diff"] = "changed by the caller"
    again = _net(monkeypatch, ("u1", "a.txt"))["a.txt"]
    assert compared == ["a.txt"] and again["diff"] == "@@ -1,1 +1,1 @@\n-one\n+two\n"
    _edit("a.txt", "two", "three")
    edits = [("u1", "a.txt")] * 2
    assert "+three" in _net(monkeypatch, *edits)["a.txt"]["diff"] and len(compared) == 2
    (workdir / "a.txt").write_text("one\n", encoding = "utf-8")
    assert _net(monkeypatch, *edits)["a.txt"]["status"] == "unchanged"
    # A file that was not there is not an empty one.
    added, filled = (
        project_files.kept_net_file_diff("b.txt", before, b"one\n") for before in (None, b"")
    )
    assert (added["status"], filled["status"]) == ("added", "modified")


def test_kept_changes_stay_within_their_size(monkeypatch):
    from core import project_files

    monkeypatch.setattr(project_files, "_net_diffs", type(project_files._net_diffs)())
    monkeypatch.setattr(project_files, "_net_diffs_bytes", 0)
    monkeypatch.setattr(project_files, "_NET_DIFFS_KEPT_BYTES", 4000)
    for at in range(20):
        project_files.kept_net_file_diff(f"{at}.txt", None, b"line\n" * 100)
    kept = project_files._net_diffs
    assert 0 < sum(map(project_files._kept_bytes, kept.values())) <= 4000
    assert project_files._net_diffs_bytes == sum(map(project_files._kept_bytes, kept.values()))
    assert next(reversed(kept))[0] == "19.txt"
    wide = ("\U0001f600\n" + "line\n" * 400).encode()
    project_files.kept_net_file_diff("wide.txt", None, wide)
    assert not kept and project_files._net_diffs_bytes == 0


def test_a_file_too_large_to_compare_is_left_out_unless_restored(chat, monkeypatch):
    from core import project_files

    workdir, _history = chat
    (workdir / "a.txt").write_text("one\n" * 10, encoding = "utf-8")
    (workdir / "b.txt").write_text("two\n" + "one\n" * 9, encoding = "utf-8")
    monkeypatch.setattr(project_files, "_NET_DIFF_FILE_MAX", 20)
    file_history.set_turn("chat-1", "u1")
    _edit("b.txt", "two", "three")
    _edit("a.txt", "one\n" * 10, "two\n" * 10)
    _edit("a.txt", "two\n" * 10, "one\n" * 10)
    found = _net(monkeypatch, ("u1", "b.txt"), ("u1", "a.txt"), ("u1", "a.txt"))
    assert {name: change["status"] for name, change in found.items()} == {"a.txt": "unchanged"}


def test_net_changes_load_one_file_at_a_time(chat, monkeypatch):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    for name in ("a.txt", "b.txt"):
        (workdir / name).write_text("one\n", encoding = "utf-8")
        _edit(name, "one", f"two {name}")
    read = []
    load = history._get_blob
    monkeypatch.setattr(history, "_get_blob", lambda blob: read.append(blob) or load(blob))
    changes = history.net_changes("chat-1", [("u1", "a.txt"), ("u1", "b.txt")])
    assert next(changes)[0] == "a.txt" and len(read) == 2
    assert next(changes)[0] == "b.txt" and len(read) == 4


def test_net_diffs_too_large_together_leave_the_counts(chat, monkeypatch):
    from routes import chat_history

    workdir, _history = chat
    file_history.set_turn("chat-1", "u1")
    names = ("a.txt", "b.txt", "c.txt")
    for name, new in zip(names, ("two", "two" * 100, "three")):
        (workdir / name).write_text("one\n", encoding = "utf-8")
        _edit(name, "one", new)
    monkeypatch.setattr(chat_history, "_NET_DIFFS_MAX", 100)
    found = _net(monkeypatch, *(("u1", name) for name in names))
    assert [found[name]["diff"] is None for name in names] == [False, True, False]
    assert (found["b.txt"]["added"], found["b.txt"]["removed"]) == (1, 1)


def test_reading_net_changes_records_nothing(chat, monkeypatch):
    workdir, history = chat
    file_history.set_turn("chat-1", "u1")
    _edit("a.txt", "", "a\n")
    (workdir / "a.txt").write_text("a\nmine\n", encoding = "utf-8")
    dump = list(history._db.iterdump())
    assert _net(monkeypatch, ("u1", "a.txt"))["a.txt"]["status"] == "added"
    assert list(history._db.iterdump()) == dump
