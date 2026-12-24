# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat keeps its files when it moves into, out of or between projects."""

import errno
import os
import random
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import file_history, moved_chats, tools
from routes import chat_history
from storage import studio_db
from utils.account_context import AccountContext, current_account_id, run_as

COSTS = b"item,cost\nrent,900\n"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.delenv("UNSLOTH_STUDIO_SANDBOX_HOME", raising = False)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_workdirs", {})
    monkeypatch.setattr(tools, "_legacy_sandbox_migrated", True)
    api = FastAPI()
    api.include_router(chat_history.router, prefix = "/api/chat")
    api.dependency_overrides[get_current_subject] = lambda: "test-user"
    yield Chats(TestClient(api))
    file_history.set_turn(None, None)


class Chats:
    def __init__(self, client):
        self.client = client
        self.turns = 0

    def chat(
        self,
        chat_id,
        project = None,
    ):
        body = {"id": chat_id, "modelType": "base", "createdAt": 1, "projectId": project}
        assert self.client.post("/api/chat/threads", json = body).status_code == 200

    def project(
        self,
        project_id,
        folder = None,
    ):
        studio_db.upsert_chat_project(
            {"id": project_id, "name": project_id, "createdAt": 1, "updatedAt": 1}
        )
        if folder:
            st = os.stat(folder)
            studio_db.set_chat_project_working_folder(
                project_id, os.path.realpath(folder), (st.st_dev, st.st_ino)
            )

    def session(self, chat_id):
        project = studio_db.get_chat_thread(chat_id)["projectId"]
        return tools.project_session_id(project) if project else chat_id

    def folder(self, session_id):
        return Path(tools.get_sandbox_workdir(session_id))

    def edit(
        self,
        chat_id,
        path,
        new,
        old = "",
    ):
        self.turns += 1
        file_history.set_turn(chat_id, f"turn-{self.turns}")
        return tools.execute_tool(
            "edit_file",
            {"path": path, "edits": [{"old_string": old, "new_string": new}]},
            session_id = self.session(chat_id),
            thread_id = chat_id,
        )

    def move(
        self,
        chat_id,
        project,
        status = 200,
    ):
        response = self.client.patch(f"/api/chat/threads/{chat_id}", json = {"projectId": project})
        assert response.status_code == status, response.text
        return response.json()

    def attach(
        self,
        chat_id,
        name = "costs.csv",
        data = COSTS,
    ):
        upload = self.client.post("/api/chat/attachment-originals", files = {"file": (name, data)})
        sha256 = upload.json()["sha256"]
        message = {
            "id": f"{chat_id}-m",
            "threadId": chat_id,
            "role": "user",
            "content": [],
            "attachments": [{"id": "a", "name": name, "original": {"sha256": sha256}}],
            "createdAt": 1,
        }
        studio_db.upsert_chat_message(message)
        self.next_turn(chat_id, sha256, name)
        return sha256, tools.sandbox_attachment_path(sha256, name)

    def next_turn(
        self,
        chat_id,
        sha256,
        name = "costs.csv",
    ):
        tools.materialize_sandbox_attachments(self.session(chat_id), [(sha256, name)])


def test_a_file_made_before_the_move_can_be_edited_after_it(app):
    app.chat("c1")
    app.project("p1")
    app.edit("c1", "notes/budget.md", "food 300\n")
    os.chmod(app.folder("c1") / "notes/budget.md", 0o755)
    moved = app.move("c1", "p1")
    assert moved["projectId"] == "p1" and not moved.get("movedFiles")
    assert "Edited" in app.edit("c1", "notes/budget.md", "food 350", old = "food 300")
    copy = app.folder("project-p1") / "notes/budget.md"
    assert copy.read_text() == "food 350\n"
    assert os.name == "nt" or copy.stat().st_mode & 0o777 == 0o755
    assert (app.folder("c1") / "notes/budget.md").read_text() == "food 300\n"


def test_an_edited_attachment_keeps_its_edits_in_both_directions(app):
    app.chat("c1")
    app.project("p1")
    sha256, path = app.attach("c1")
    app.edit("c1", path, "rent,950", old = "rent,900")
    app.move("c1", "p1")
    app.next_turn("c1", sha256)
    assert "rent,950" in (app.folder("project-p1") / path).read_text()
    app.edit("c1", path, "rent,975", old = "rent,950")
    app.move("c1", None)
    app.next_turn("c1", sha256)
    assert "rent,975" in (app.folder("c1") / path).read_text()


def test_an_untouched_attachment_is_left_to_the_next_turn(app):
    app.chat("c1")
    app.project("p1")
    _sha256, path = app.attach("c1")
    assert not app.move("c1", "p1").get("movedFiles")
    assert not (app.folder("project-p1") / path).exists()


def test_leaving_a_project_takes_only_what_the_chat_made_there(app):
    app.project("p1")
    app.project("p2")
    app.chat("c1", "p1")
    app.chat("c2", "p1")
    app.edit("c2", "shared.md", "from the other chat\n")
    app.edit("c1", "mine.md", "one\n")
    app.edit("c1", "shared.md", "from this chat", old = "from the other chat")
    (app.folder("project-p1") / "by-hand.md").write_text("typed by the user\n")
    app.move("c1", "p2")
    assert [p.name for p in app.folder("project-p2").iterdir()] == ["mine.md"]
    app.edit("c1", "mine.md", "two", old = "one")
    app.move("c1", None)
    assert (app.folder("c1") / "mine.md").read_text() == "two\n"
    assert (app.folder("project-p1") / "mine.md").read_text() == "one\n"


def test_a_file_that_may_be_another_chats_stays_and_is_named(app):
    app.project("p1")
    app.chat("c1", "p1")
    store, folder = file_history.store(), str(app.folder("project-p1"))
    theirs = store.begin("c2", folder, "t", {})
    app.edit("c1", "during.md", "1\n")
    store.end(theirs, tools._history_walk(folder)[0])
    app.edit("c1", "after.md", "2\n")
    assert app.move("c1", None).get("movedFiles")["kept"] == ["during.md"]
    assert [p.name for p in app.folder("c1").glob("*.md")] == ["after.md"]


def test_a_file_the_project_already_has_is_never_replaced(app):
    app.project("p1")
    app.chat("theirs", "p1")
    app.edit("theirs", "budget.md", "theirs\n")
    for chat in ("left", "right"):
        app.chat(chat)
        app.edit(chat, "budget.md", f"{chat}\n")
    assert app.move("left", "p1").get("movedFiles", {}).get("renamed") == {
        "budget.md": "budget (2).md"
    }
    assert app.move("right", "p1").get("movedFiles", {}).get("renamed") == {
        "budget.md": "budget (3).md"
    }
    folder = app.folder("project-p1")
    texts = [(folder / f"budget{n}.md").read_text() for n in ("", " (2)", " (3)")]
    assert texts == ["theirs\n", "left\n", "right\n"]
    app.edit("left", "budget (2).md", "edited", old = "left")
    app.move("left", None)
    assert (app.folder("left") / "budget.md").read_text() == "edited\n"
    app.move("left", "p1")
    assert len(list(folder.iterdir())) == 3
    assert (folder / "budget.md").read_text() == "theirs\n"


def test_a_file_another_chat_made_with_the_same_text_is_not_replaced_later(app):
    app.project("p1")
    app.project("p2")
    app.chat("theirs", "p1")
    app.edit("theirs", "requirements.txt", "numpy\n")
    app.chat("c1")
    app.edit("c1", "requirements.txt", "numpy\n")
    app.move("c1", "p1")
    app.move("c1", "p2")
    app.edit("c1", "requirements.txt", "pandas", old = "numpy")
    moved = app.move("c1", "p1").get("movedFiles", {}).get("renamed")
    assert moved == {"requirements.txt": "requirements (2).txt"}
    assert (app.folder("project-p1") / "requirements.txt").read_text() == "numpy\n"


@pytest.mark.parametrize("starts_in", ["p1", None])
def test_a_file_changed_by_someone_else_replaces_nothing_and_is_not_replaced(app, starts_in):
    app.project("p1")
    app.chat("c1", starts_in)
    app.edit("c1", "data.csv", "chat\n")
    if starts_in is None:
        app.move("c1", "p1")
    (app.folder("project-p1") / "data.csv").write_text("typed by the user\n")
    moved = app.move("c1", None).get("movedFiles")
    name = "data (2).csv" if starts_in is None else "data.csv"
    assert (moved or {}).get("renamed") == (None if starts_in else {"data.csv": name})
    assert (app.folder("c1") / name).read_text() == "typed by the user\n"
    app.edit("c1", name, "chat again", old = "typed by the user")
    app.move("c1", "p1")
    texts = {p.read_text() for p in app.folder("project-p1").glob("*.csv")}
    assert {"typed by the user\n", "chat again\n"} <= texts
    assert (app.folder("project-p1") / "data.csv").read_text() == "typed by the user\n"


def test_moving_back_updates_only_the_version_this_chat_left(app):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "a1\n")
    app.edit("c1", "b.md", "b1\n")
    app.move("c1", "p1")
    app.edit("c1", "a.md", "a2", old = "a1")
    app.edit("c1", "b.md", "b2", old = "b1")
    (app.folder("c1") / "b.md").write_text("typed by the user\n")
    moved = app.move("c1", None).get("movedFiles")
    assert moved["renamed"] == {"b.md": "b (2).md"}
    own = {p.name: p.read_text() for p in app.folder("c1").glob("*.md")}
    assert own == {"a.md": "a2\n", "b.md": "typed by the user\n", "b (2).md": "b2\n"}


def test_nothing_is_added_to_a_folder_of_the_users_own(app, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hi')\n")
    app.project("p1", repo)
    app.chat("c1")
    sha256, path = app.attach("c1")
    app.edit("c1", path, "rent,950", old = "rent,900")
    app.edit("c1", "budget.md", "food 300\n")
    moved = app.move("c1", "p1").get("movedFiles")
    assert moved == {"kept": ["budget.md"], "renamed": {}, "ownFolder": True}
    assert sorted(p.name for p in repo.iterdir()) == [tools._ATTACHMENTS_DIR, "main.py"]
    assert (repo / tools._ATTACHMENTS_DIR / ".gitignore").read_text() == "*\n"
    app.next_turn("c1", sha256)
    assert "rent,950" in (repo / path).read_text()


def test_a_file_the_users_own_folder_already_has_is_not_named_as_left_behind(app, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    app.project("p1", repo)
    app.chat("c1", "p1")
    app.edit("c1", "same.py", "1\n")
    app.edit("c1", "changed.py", "1\n")
    app.move("c1", None)
    app.edit("c1", "changed.py", "2", old = "1")
    assert app.move("c1", "p1").get("movedFiles")["kept"] == ["changed.py"]
    assert (repo / "changed.py").read_text() == "1\n"


@pytest.mark.skipif(os.name == "nt", reason = "creating links needs a privilege there")
def test_links_are_not_followed_on_either_side(app, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret\n")
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "data/new.md", "mine\n")
    app.edit("c1", "note.md", "mine\n")
    os.symlink(outside / "secret.txt", app.folder("c1") / "secret.txt")
    os.symlink(outside, app.folder("c1") / "dir")
    os.symlink(outside, app.folder("project-p1") / "data")
    os.symlink(outside / "secret.txt", app.folder("project-p1") / "note.md")
    moved = app.move("c1", "p1").get("movedFiles")
    assert moved["kept"] == ["data/new.md"] and moved["renamed"] == {"note.md": "note (2).md"}
    assert not (app.folder("project-p1") / "secret.txt").exists()
    assert [p.name for p in outside.iterdir()] == ["secret.txt"]
    assert (outside / "secret.txt").read_text() == "secret\n"


def test_what_is_too_large_or_rebuilt_stays_and_is_named(app, monkeypatch):
    monkeypatch.setattr(moved_chats, "MAX_BYTES", 10)
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "small.md", "small\n")
    app.edit("c1", "large.md", "l" * 50)
    for folder in ("node_modules", ".git", "__pycache__"):
        (app.folder("c1") / folder).mkdir()
        (app.folder("c1") / folder / "x").write_text("x")
    moved = app.move("c1", "p1").get("movedFiles")
    assert moved["kept"] == [".git", "node_modules", "large.md"]
    assert [p.name for p in app.folder("project-p1").iterdir()] == ["small.md"]


def test_folders_the_walk_passes_over_are_named(app):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", ".github/workflows/ci.yml", "on: push\n")
    left = [".vscode", "only/dots/.github", "repo/.git", "repo/.github"]
    for rel in ("repo/src/a.py", ".cache/x", *(f"{folder}/x" for folder in left)):
        path = app.folder("c1") / rel
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text("x")
    assert app.move("c1", "p1")["movedFiles"]["kept"] == left
    folder = app.folder("project-p1")
    assert (folder / ".github/workflows/ci.yml").exists() and (folder / "repo/src/a.py").exists()


def test_a_failed_copy_leaves_the_chat_and_the_project_as_they_were(app, monkeypatch):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    app.edit("c1", "b.md", "22\n")
    install = tools._install_upload

    def disk_full(workdir, name, *args):
        if name == "b.md":
            raise OSError(errno.ENOSPC, "No space left on device")
        return install(workdir, name, *args)

    monkeypatch.setattr(tools, "_install_upload", disk_full)
    assert "No space left on device" in app.move("c1", "p1", status = 500)["detail"]
    assert studio_db.get_chat_thread("c1")["projectId"] is None
    assert list(app.folder("project-p1").iterdir()) == []


def test_a_refused_write_takes_the_copies_back(app):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    body = {"projectId": "p1", "expectedTitle": "another title"}
    assert app.client.patch("/api/chat/threads/c1", json = body).status_code == 409
    assert list(app.folder("project-p1").iterdir()) == []


@pytest.mark.parametrize("failure", ["refused write", "disk full"])
def test_a_failed_move_back_restores_the_older_copies(app, monkeypatch, failure):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "notes/a.md", "a1\n")
    app.edit("c1", "b.md", "b1 and more\n")
    app.move("c1", "p1")
    app.edit("c1", "notes/a.md", "a2", old = "a1")
    app.edit("c1", "b.md", "b2", old = "b1")
    own = app.folder("c1")
    before = (own / "notes/a.md").stat()

    def texts():
        files = [p for p in own.rglob("*") if p.is_file() and p.name != ".unsloth_sandbox"]
        return {p.relative_to(own).as_posix(): p.read_text() for p in files}

    install = tools._install_upload

    def disk_full(workdir, name, *args):
        if name == "b.md":
            raise OSError(errno.ENOSPC, "No space left on device")
        return install(workdir, name, *args)

    with monkeypatch.context() as patch:
        if failure == "disk full":
            patch.setattr(tools, "_install_upload", disk_full)
        body = {"projectId": None}
        if failure == "refused write":
            body["expectedTitle"] = "another title"
        status = app.client.patch("/api/chat/threads/c1", json = body).status_code
    assert status == (409 if failure == "refused write" else 500)
    assert studio_db.get_chat_thread("c1")["projectId"] == "p1"
    assert texts() == {"notes/a.md": "a1\n", "b.md": "b1 and more\n"}
    assert (own / "notes/a.md").stat().st_mtime_ns == before.st_mtime_ns
    app.edit("c1", "notes/a.md", "a3", old = "a2")
    assert not app.move("c1", None).get("movedFiles")
    assert texts() == {"notes/a.md": "a3\n", "b.md": "b2 and more\n"}


@pytest.mark.parametrize("cap", ["CHAT_CAP_CHECKPOINTS", "GLOBAL_CAP_BYTES"])
def test_a_long_chat_still_takes_the_files_it_made_first(app, monkeypatch, cap):
    app.project("p1")
    app.chat("c2", "p1")
    app.edit("c2", "shared.md", "theirs\n")
    app.chat("c1", "p1")
    app.edit("c1", "first.md", "1\n")
    app.edit("c1", "shared.md", "ours", old = "theirs")
    monkeypatch.setattr(file_history, cap, 2 if cap == "CHAT_CAP_CHECKPOINTS" else 1)
    for n in range(1, 5):
        app.edit("c1", "log.md", f"{n}\n" if n == 1 else f"{n}", old = "" if n == 1 else f"{n - 1}")
    store = file_history.store()
    store.gc()
    (app.folder("project-p1") / "shared.md").unlink()
    app.edit("c1", "shared.md", "again\n")
    kept = store._db.execute("SELECT rel_path FROM file_versions").fetchall()
    assert ("first.md",) not in kept
    assert not app.move("c1", None).get("movedFiles")
    assert sorted(p.name for p in app.folder("c1").glob("*.md")) == [
        "first.md",
        "log.md",
        "shared.md",
    ]
    app.client.request("DELETE", "/api/chat/threads", json = {"ids": ["c1"]})
    assert not store.owned_by("c1", app.folder("project-p1"), "project-p1")


def test_a_volume_without_hard_links_gets_only_the_files(app, monkeypatch):
    def no_links(*args, **kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")

    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    monkeypatch.setattr(os, "link", no_links)
    app.move("c1", "p1")
    assert [p.name for p in app.folder("project-p1").iterdir()] == ["a.md"]


def test_a_project_whose_drive_is_gone_does_not_trap_its_chats(app):
    app.project("p1")
    app.chat("empty")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    app.chat("inside", "p1")
    app.edit("inside", "b.md", "2\n")
    root = Path(studio_db.get_chat_project("p1")["rootPath"])
    root.rename(root.with_name("unplugged"))
    app.move("inside", None)
    app.move("empty", "p1")
    assert "unavailable" in app.move("c1", "p1", status = 503)["detail"]
    assert studio_db.get_chat_thread("c1")["projectId"] is None


def test_saving_the_whole_chat_record_with_another_project_moves_the_files_too(app):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    app.chat("c1", "p1")
    assert (app.folder("project-p1") / "a.md").read_text() == "1\n"


def test_what_a_running_reply_writes_after_the_move_comes_along(app, monkeypatch):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", "p1")
        (app.folder("c1") / "a.md").write_text("finished\n")
        (app.folder("c1") / "late.md").write_text("late\n")
        time.sleep(0.05)
        assert not (app.folder("project-p1") / "late.md").exists()
    deadline = time.monotonic() + 10
    while not (app.folder("project-p1") / "late.md").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (app.folder("project-p1") / "late.md").read_text() == "late\n"
    assert (app.folder("project-p1") / "a.md").read_text() == "finished\n"


@pytest.mark.parametrize("when", ["during the copy", "in the backup", "before the undo"])
def test_an_edit_another_chat_makes_during_a_move_is_kept(app, monkeypatch, when):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "one\n")
    app.move("c1", "p1")
    app.move("c1", None)
    app.edit("c1", "a.md", "two", old = "one")
    folder = app.folder("project-p1")
    chunks, finish, undo = (
        moved_chats._chunks,
        moved_chats.MovedFiles.finish,
        moved_chats.MovedFiles.undo,
    )

    def edited_while_streaming(source, digest):
        yield from chunks(source, digest)
        # The first pass only compares the two files.
        if list(folder.glob(".tmp-*")):
            (folder / "a.md").write_text("theirs\n")

    def edited_backup(moved):
        for spare in folder.glob(".tmp-*"):
            spare.write_text("theirs\n")
        finish(moved)

    def edited_copy(moved):
        (folder / "a.md").write_text("theirs\n")
        undo(moved)

    body, status = {"projectId": "p1"}, 200
    if when == "during the copy":
        monkeypatch.setattr(moved_chats, "_chunks", edited_while_streaming)
        expected = {"a.md": "theirs\n", "a (2).md": "two\n"}
    elif when == "in the backup":
        monkeypatch.setattr(moved_chats.MovedFiles, "finish", edited_backup)
        expected = {"a.md": "two\n", "a (2).md": "theirs\n"}
    else:
        monkeypatch.setattr(moved_chats.MovedFiles, "undo", edited_copy)
        body["expectedTitle"], status = "another title", 409
        expected = {"a.md": "theirs\n", "a (2).md": "one\n"}
    assert app.client.patch("/api/chat/threads/c1", json = body).status_code == status
    assert {p.name: p.read_text() for p in folder.iterdir()} == expected


@pytest.mark.parametrize("when", ["between the renames", "after the undo's check", "in the backup"])
def test_an_edit_between_two_steps_of_a_move_is_kept(app, monkeypatch, when):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "one\n")
    app.move("c1", "p1")
    app.move("c1", None)
    app.edit("c1", "a.md", "two", old = "one")
    folder = app.folder("project-p1")
    page, new = folder / "a.md", folder / "theirs"
    replace, file_digest = os.replace, tools._file_digest

    def replaced(old, name, **at):
        replace(old, name, **at)
        if ".tmp-" in str(name) and when == "between the renames":
            page.write_text("theirs\n")

    def hashed(path, *args):
        digest = file_digest(path, *args)
        if ".tmp-" in path and when == "in the backup":
            Path(path).write_text("theirs\n")
        elif path == str(page) and when == "after the undo's check" and list(folder.glob(".tmp-*")):
            new.write_text("theirs\n")
            replace(new, page)
        return digest

    monkeypatch.setattr(os, "replace", replaced)
    monkeypatch.setattr(tools, "_file_digest", hashed)
    body, status, expected = {"projectId": "p1"}, 200, {"theirs\n", "two\n"}
    if when == "after the undo's check":
        body["expectedTitle"], status, expected = "another title", 409, {"theirs\n", "one\n"}
    assert app.client.patch("/api/chat/threads/c1", json = body).status_code == status
    assert {p.read_text() for p in folder.iterdir()} == expected
    assert not list(folder.glob(".tmp-*"))


@pytest.mark.parametrize("when", ["before the copy", "after the copy"])
def test_what_another_chat_writes_in_the_project_replaces_nothing_of_the_leaving_chat(
    app, monkeypatch, when
):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "one\n")
    app.move("c1", "p1")
    app.edit("c1", "a.md", "two", old = "one")
    chunks, edited = moved_chats._chunks, []

    def read(source, digest):
        yield from chunks(source, digest)
        edited.append(None)
        if len(edited) == (1 if when == "before the copy" else 2):
            (app.folder("project-p1") / "a.md").write_text("theirs\n")

    monkeypatch.setattr(moved_chats, "_chunks", read)
    app.move("c1", None)
    mine = "one\n" if when == "before the copy" else "two\n"
    texts = {p.name: p.read_text() for p in app.folder("c1").glob("*.md")}
    assert texts == {"a.md": mine, "a (2).md": "theirs\n"}


@pytest.mark.parametrize("ends", ["during the copy", "after the move"])
def test_a_reply_that_starts_during_the_copy_brings_its_files(app, monkeypatch, ends):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    own, reply = app.folder("c1"), []
    copy_file = moved_chats._copy_file

    def finish_reply():
        (own / "a.md").write_text("finished\n")
        (own / "late.md").write_text("late\n")
        reply[0].__exit__(None, None, None)

    def reply_starts(*args):
        copied = copy_file(*args)
        if not reply:
            reply.append(active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"))
            reply[0].__enter__()
            if ends == "during the copy":
                finish_reply()
        return copied

    monkeypatch.setattr(moved_chats, "_copy_file", reply_starts)
    app.move("c1", "p1")
    if ends == "after the move":
        finish_reply()
    wait_for_late_copies()
    texts = {p.name: p.read_text() for p in app.folder("project-p1").glob("*.md")}
    assert texts == {"a.md": "finished\n", "late.md": "late\n"}


def test_a_file_another_chat_makes_anew_during_a_move_is_not_taken_along(app, monkeypatch):
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat, "p1")
    app.edit("c1", "a.md", "mine\n")
    folder, copy_file = app.folder("project-p1"), moved_chats._copy_file

    def made_anew(*args):
        copied = copy_file(*args)
        monkeypatch.setattr(moved_chats, "_copy_file", copy_file)
        store = file_history.store()
        token = store.begin("c2", str(folder), "delete", tools._history_walk(str(folder))[0])
        (folder / "a.md").unlink()
        store.end(token, tools._history_walk(str(folder))[0])
        app.edit("c2", "a.md", "theirs\n")
        return copied

    monkeypatch.setattr(moved_chats, "_copy_file", made_anew)
    app.move("c1", None)
    assert {p.name: p.read_text() for p in app.folder("c1").glob("*.md")} == {"a.md": "mine\n"}
    assert (folder / "a.md").read_text() == "theirs\n"


def wait_for_late_copies():
    for thread in threading.enumerate():
        if thread.name == "moved-chat-files":
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.parametrize("last", [None, "p1"])
def test_a_folder_passed_through_never_replaces_the_finished_file(app, monkeypatch, last):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    copy_files, start = moved_chats._copy_files, threading.Event()

    def in_order(thread_id, old, new, *args):
        # Holds back the late copy from one folder, where each folder has its own.
        if threading.current_thread().name == "moved-chat-files" and old == last:
            start.wait(1)
        try:
            return copy_files(thread_id, old, new, *args)
        finally:
            if threading.current_thread().name == "moved-chat-files" and old != last:
                start.set()

    monkeypatch.setattr(moved_chats, "_copy_files", in_order)
    app.project("p1")
    app.project("p2")
    app.chat("c1")
    app.edit("c1", "a.md", "partial\n")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", "p1")
        app.move("c1", "p2")
        (app.folder("c1") / "a.md").write_text("finished\n")
    wait_for_late_copies()
    assert [p.name for p in app.folder("project-p2").glob("*.md")] == ["a.md"]
    assert (app.folder("project-p2") / "a.md").read_text() == "finished\n"


def test_replies_in_two_folders_both_bring_their_late_files(app, monkeypatch):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    app.project("p2")
    app.chat("c1")
    app.edit("c1", "a.md", "first\n")
    app.edit("c1", "b.md", "partial\n")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", "p1")
        (app.folder("c1") / "a.md").write_text("first reply\n")
        (app.folder("c1") / "b.md").write_text("finished\n")
        with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
            app.move("c1", "p2")
            (app.folder("project-p1") / "a.md").write_text("second reply\n")
    wait_for_late_copies()
    folder = app.folder("project-p2")
    texts = {p.name: p.read_text() for p in folder.glob("*.md")}
    assert texts == {"a.md": "second reply\n", "b.md": "finished\n"}


def test_an_attachment_edited_on_both_sides_is_the_one_the_next_turn_reads(app):
    app.project("p1")
    app.chat("c1", "p1")
    sha256, path = app.attach("c1")
    app.edit("c1", path, "rent,950", old = "rent,900")
    app.move("c1", None)
    app.edit("c1", path, "rent,975", old = "rent,950")
    assert not app.move("c1", "p1").get("movedFiles")
    app.next_turn("c1", sha256)
    assert "rent,975" in (app.folder("project-p1") / path).read_text()


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_attachment_another_chat_edited_is_not_replaced(app, when):
    app.project("p1")
    app.chat("c1", "p1")
    _sha256, path = app.attach("c1")
    if when == "before":
        app.chat("c2", "p1")
        app.attach("c2")
        app.edit("c2", path, "rent,1", old = "rent,900")
    else:
        app.edit("c1", path, "rent,950", old = "rent,900")
    app.move("c1", None)
    if when == "after":
        app.chat("c2", "p1")
        app.attach("c2")
        app.edit("c2", path, "rent,1", old = "rent,950")
    app.edit("c1", path, "rent,975", old = "rent,1" if when == "before" else "rent,950")
    renamed = app.move("c1", "p1")["movedFiles"]["renamed"]
    assert renamed == {path: path.replace("costs.csv", "costs (2).csv")}
    assert "rent,1\n" in (app.folder("project-p1") / path).read_text()


def test_another_chats_edit_of_a_brought_attachment_does_not_replace_the_private_copy(app):
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat)
    path = app.attach("c1")[1]
    app.edit("c1", path, "rent,950", old = "rent,900")
    app.move("c1", "p1")
    app.move("c2", "p1")
    app.attach("c2")
    app.edit("c2", path, "rent,1", old = "rent,950")
    renamed = app.move("c1", None)["movedFiles"]["renamed"]
    assert renamed == {path: path.replace("costs.csv", "costs (2).csv")}
    assert "rent,950" in (app.folder("c1") / path).read_text()


@pytest.mark.parametrize("size", [1, 50])
def test_a_place_another_chat_took_over_is_not_carried_along(app, size):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "one\n")
    app.move("c1", "p1")
    app.move("c1", None)
    app.chat("c2", "p1")
    app.edit("c2", "a.md", "theirs " * size, old = "one")
    app.edit("c1", "a.md", "two", old = "one")
    assert app.move("c1", "p1")["movedFiles"]["renamed"] == {"a.md": "a (2).md"}
    app.edit("c1", "a (2).md", "three", old = "two")
    assert not app.move("c1", None).get("movedFiles")
    assert {p.name: p.read_text() for p in app.folder("c1").glob("*.md")} == {"a.md": "three\n"}
    app.move("c1", "p1")
    assert {p.name for p in app.folder("project-p1").glob("*.md")} == {"a.md", "a (2).md"}
    assert "theirs" in (app.folder("project-p1") / "a.md").read_text()


def test_a_file_too_large_to_move_is_not_replaced_by_a_new_one_of_its_name(app, monkeypatch):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "one\n")
    app.move("c1", "p1")
    app.move("c1", None)
    app.move("c1", "p1")
    app.edit("c1", "a.md", "large " * 20, old = "one")
    (app.folder("c1") / "a.md").unlink()
    monkeypatch.setattr(moved_chats, "MAX_BYTES", 50)
    assert app.move("c1", None)["movedFiles"]["kept"] == ["a.md"]
    app.edit("c1", "a.md", "new\n")
    assert app.move("c1", "p1")["movedFiles"]["renamed"] == {"a.md": "a (2).md"}
    monkeypatch.setattr(moved_chats, "MAX_BYTES", 5000)
    app.move("c1", None)
    texts = sorted(p.read_text()[:5] for p in app.folder("c1").glob("*.md"))
    assert texts == ["large", "new\n"]


def test_a_new_file_does_not_replace_older_copies_of_one_that_stayed_behind(app, monkeypatch):
    for project in ("p1", "p2"):
        app.project(project)
    app.chat("c1")
    app.edit("c1", "a.md", "large " * 20)
    app.move("c1", "p2")
    app.move("c1", None)
    with monkeypatch.context() as patch:
        patch.setattr(moved_chats, "MAX_BYTES", 50)
        assert app.move("c1", "p1")["movedFiles"]["kept"] == ["a.md"]
    app.edit("c1", "a.md", "new\n")
    assert app.move("c1", "p2")["movedFiles"]["renamed"] == {"a.md": "a (2).md"}
    assert (app.folder("project-p2") / "a.md").read_text() == "large " * 20


def test_a_file_already_there_stays_this_chats_when_the_move_is_full(app, monkeypatch):
    app.project("p1")
    app.chat("c1", "p1")
    app.edit("c1", "a.md", "one\n")
    (app.folder("project-p1") / "a.md").write_text("typed by the user\n")
    app.move("c1", None)
    with monkeypatch.context() as patch:
        patch.setattr(moved_chats, "MAX_BYTES", 5)
        assert not app.move("c1", "p1").get("movedFiles")
    app.edit("c1", "a.md", "two", old = "typed by the user")
    app.project("p2")
    app.move("c1", "p2")
    assert (app.folder("project-p2") / "a.md").read_text() == "two\n"


def test_a_late_file_does_not_take_the_place_of_what_the_next_turn_wrote(app, monkeypatch):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "partial\n")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", "p1")
        app.edit("c1", "a.md", "next turn", old = "partial")
        (app.folder("c1") / "a.md").write_text("finished\n")
    wait_for_late_copies()
    app.project("p2")
    app.move("c1", "p2")
    texts = {p.name: p.read_text() for p in app.folder("project-p2").glob("*.md")}
    assert texts == {"a.md": "next turn\n", "a (2).md": "finished\n"}


@pytest.mark.parametrize("edit", ["done", "running", "then the reply's own"])
def test_another_chats_edit_after_the_move_does_not_replace_the_copy(app, monkeypatch, edit):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat, "p1")
    app.edit("c1", "a.md", "mine\n")
    folder = app.folder("project-p1")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", None)
        if edit == "running":
            file_history.store().begin("c2", folder, "t", tools._history_walk(str(folder))[0])
            (folder / "a.md").write_text("theirs\n")
        else:
            app.edit("c2", "a.md", "theirs", old = "mine")
        if edit == "then the reply's own":
            (folder / "a.md").write_text("finished\n")
    wait_for_late_copies()
    texts = {p.name: p.read_text() for p in app.folder("c1").glob("*.md")}
    if edit == "then the reply's own":
        assert texts == {"a.md": "finished\n"}
    else:
        assert texts == {"a.md": "mine\n", "a (2).md": "theirs\n"}


def test_an_edit_beside_another_chats_server_keeps_its_name(app, monkeypatch):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat, "p1")
    app.edit("c1", "a.md", "one\n")
    folder = app.folder("project-p1")
    file_history.store().begin("c2", folder, "server", tools._history_walk(str(folder))[0])
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", None)
        monkeypatch.setattr(app, "session", lambda chat: "project-p1")
        app.edit("c1", "a.md", "two", old = "one")
    wait_for_late_copies()
    assert {p.name: p.read_text() for p in app.folder("c1").glob("*.md")} == {"a.md": "two\n"}


def test_another_chats_text_taken_through_a_project_replaces_nothing_at_home(app):
    for project in ("p1", "p2"):
        app.project(project)
    app.chat("c1")
    app.edit("c1", "a.md", "the only original\n")
    app.move("c1", "p1")
    app.chat("c2", "p1")
    app.edit("c2", "a.md", "theirs", old = "the only original")
    app.move("c1", "p2")
    assert app.move("c1", None)["movedFiles"]["renamed"] == {"a.md": "a (2).md"}
    texts = {p.name: p.read_text() for p in app.folder("c1").glob("*.md")}
    assert texts == {"a.md": "the only original\n", "a (2).md": "theirs\n"}
    app.edit("c1", "a (2).md", "mine now", old = "theirs")
    app.move("c1", "p2")
    texts = {p.name: p.read_text() for p in app.folder("project-p2").glob("*.md")}
    assert texts == {"a.md": "mine now\n", "a (2).md": "the only original\n"}


def test_a_shared_attachment_edited_after_the_move_does_not_replace_the_copy(app, monkeypatch):
    from state import active_generations

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat, "p1")
        path = app.attach(chat)[1]
    app.edit("c1", path, "rent,950", old = "rent,900")
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
        app.move("c1", None)
        app.edit("c2", path, "rent,1", old = "rent,950")
    wait_for_late_copies()
    assert "rent,950" in (app.folder("c1") / path).read_text()


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("tool", ["generate_image", "generate_video"])
def test_a_generated_picture_or_video_comes_along(app, monkeypatch, tool, late):
    from core.inference import generate_image_tool, generate_video_tool
    from state import active_generations

    def generate(arguments, *, workdir, **_kwargs):
        Path(workdir, "made.bin").write_bytes(b"pixels")
        return 'Saved.\n__FILES__:[{"name": "made.bin", "size": 6}]\n__IMAGES__:["made.bin"]'

    monkeypatch.setattr(moved_chats, "_POLL_S", 0.01)
    module = generate_image_tool if tool == "generate_image" else generate_video_tool
    monkeypatch.setattr(module, f"run_{tool}", generate)
    app.project("p1")
    for chat in ("c1", "c2"):
        app.chat(chat, "p1")

    def run():
        file_history.set_turn("c1", "t")
        tools.execute_tool(tool, {}, session_id = "project-p1", thread_id = "c1")

    if late:
        with active_generations.ActiveGeneration(threading.Event(), thread_id = "c1"):
            app.move("c1", None)
            run()
        wait_for_late_copies()
    else:
        run()
        app.edit("c2", "b.md", "theirs\n")
        app.move("c2", None)
        assert not (app.folder("c2") / "made.bin").exists()
        app.move("c1", None)
    assert (app.folder("c1") / "made.bin").read_bytes() == b"pixels"
    assert not app.move("c1", "p1").get("movedFiles")
    assert [p.name for p in app.folder("project-p1").glob("*.bin")] == ["made.bin"]


class Model:
    NAMES = ("a.md", "b.md", "a (2).md")

    def __init__(self, app, seed):
        self.app, self.random, self.log = app, random.Random(seed), []
        self.chats = ("c1", "c2")
        self.older = {}  # text -> every text it was made from
        self.deleted = {chat: set() for chat in self.chats}
        self.at = dict.fromkeys(self.chats)
        self.held = {chat: set() for chat in self.chats}  # paths of its own files where it works
        self.maybe = {chat: set() for chat in self.chats}  # left there earlier, and untouched since
        self.left = {}  # (chat, folder) -> what it held there when it left
        self.stayed = {}  # (chat, folder) -> what was too large to leave it
        app.project("p1")
        app.project("p2")
        for chat in self.chats:
            app.chat(chat)

    def folder(self, chat, place):
        return self.app.folder(f"project-{place}" if place else chat)

    def files(self, folder):
        return {p.name: p.read_text() for p in folder.glob("*.md")}

    def step(self):
        chat = self.random.choice(self.chats)
        action = self.random.choices(("write", "delete", "move", "refused"), (5, 1, 4, 1))[0]
        self.log.append((chat, action))
        getattr(self, action)(chat)

    def call(self, chat, change):
        self.app.turns += 1
        folder = str(self.folder(chat, self.at[chat]))
        store = file_history.store()
        token = store.begin(chat, folder, f"t{self.app.turns}", tools._history_walk(folder)[0])
        change()
        store.end(token, tools._history_walk(folder)[0])

    def here(self, chat):
        return [
            c for c in self.chats if c == chat or (self.at[chat] and self.at[c] == self.at[chat])
        ]

    def write(self, chat):
        folder = self.folder(chat, self.at[chat])
        files = self.files(folder)
        name = self.random.choice([*self.NAMES, *files])
        self.app.turns += 1
        text = f"{self.app.turns} " + "x" * self.random.choice((0, 5, 40))
        if name in files:
            self.older[text] = self.older[files[name]] | {files[name]}
        else:
            if self.older and self.random.random() < 0.2:
                text = self.random.choice(sorted(self.older))
            self.older[text] = self.older.get(text, set()) | self.deleted[chat]
            for other in self.here(chat):
                self.held[other].discard(name)
                self.maybe[other].discard(name)
            self.held[chat].add(name)
        self.log.append((name, text))
        self.call(chat, lambda: (folder / name).write_text(text))

    def delete(self, chat):
        folder = self.folder(chat, self.at[chat])
        files = self.files(folder)
        if not files:
            return
        name = self.random.choice(sorted(files))
        self.log.append(name)
        for other in self.chats:
            self.stayed.get((other, self.at[chat]), set()).discard(name)
        for other in self.here(chat):
            if name in self.held[other] | self.maybe[other]:
                self.deleted[other] |= {files[name]} | self.older[files[name]]
            self.held[other].discard(name)
            self.maybe[other].discard(name)
        self.call(chat, (folder / name).unlink)

    def refused(self, chat):
        to = self.random.choice([p for p in (None, "p1", "p2") if p != self.at[chat]])
        folders = [self.folder(c, p) for c in self.chats for p in (None, "p1", "p2")]
        before = [self.files(folder) for folder in folders]
        body = {"projectId": to, "expectedTitle": "another title"}
        assert self.app.client.patch(f"/api/chat/threads/{chat}", json = body).status_code == 409
        assert [self.files(folder) for folder in folders] == before

    def move(self, chat):
        at, to = (
            self.at[chat],
            self.random.choice([p for p in (None, "p1", "p2") if p != self.at[chat]]),
        )
        old, new = self.folder(chat, at), self.folder(chat, to)
        source, before = self.files(old), self.files(new)
        moved = self.app.move(chat, to).get("movedFiles") or {"kept": [], "renamed": {}}
        after, renamed, kept = self.files(new), moved["renamed"], set(moved["kept"])
        self.log.append((at, to, source, before, moved, after))
        assert self.files(old) == source
        carried = self.held[chat] if at else set(source)
        size = sum(len(source[name]) for name in carried | (self.maybe[chat] & source.keys()))
        assert not kept or (kept <= source.keys() and size > moved_chats.MAX_BYTES)
        places, either = {}, set()
        for name in sorted(carried - kept):
            same = {place for place, text in after.items() if text == source[name]}
            place = renamed.get(name) or next(iter(sorted(same, key = lambda p: p != name)), None)
            assert place in same, f"{name} is not where the chat was told"
            if name in renamed or len(same) == 1:
                places[name] = place
            else:
                either |= same  # files with the same text: which one is its own cannot be told
        assert len(set(renamed.values())) == len(renamed)
        for name, text in before.items():
            older = self.older[after[name]] | self.deleted[chat]
            assert after[name] == text or text in older, f"{name} was replaced"
        allowed = {source[name] for name in carried | (self.maybe[chat] & source.keys())}
        for name in after.keys() - before.keys():
            assert after[name] in allowed, f"{name} is not this chat's"
        self.left[chat, at] = {n: source[n] for n in carried | (self.maybe[chat] & source.keys())}
        self.stayed.setdefault((chat, at), set()).update(kept)
        stayed = self.stayed.get((chat, to), set())
        self.at[chat], self.held[chat] = to, set(places.values()) if to else set(after)
        earlier = self.left.get((chat, to), {})
        self.maybe[chat] = {
            name
            for name, text in after.items()
            if to
            and name not in self.held[chat]
            and (earlier.get(name) == text or text in allowed or name in stayed | either)
        }


@pytest.mark.parametrize("seed", range(40))
def test_two_chats_moving_and_editing_the_same_names(app, monkeypatch, seed):
    if seed % 4 == 1:
        monkeypatch.setattr(file_history, "CHAT_CAP_CHECKPOINTS", 3)
    if seed % 4 == 2:
        monkeypatch.setattr(moved_chats, "MAX_BYTES", 60)
    model = Model(app, seed)
    try:
        for _ in range(25):
            model.step()
    except AssertionError as exc:
        raise AssertionError("\n".join(map(str, [exc, *model.log]))) from exc


def test_rewind_after_a_move_leaves_the_projects_other_files_alone(app):
    app.project("p1")
    app.chat("theirs", "p1")
    app.edit("theirs", "budget.md", "theirs\n")
    app.chat("c1")
    app.edit("c1", "budget.md", "food 300\n")
    app.move("c1", "p1")
    app.edit("c1", "budget (2).md", "food 350", old = "food 300")
    turns = [f"turn-{n}" for n in range(1, app.turns + 1)]
    report = app.client.post("/api/chat/threads/c1/rewind", json = {"turn_ids": turns}).json()
    assert report["deleted"] == ["budget.md"] and report["restored"] == ["budget (2).md"]
    folder = app.folder("project-p1")
    assert (folder / "budget.md").read_text() == "theirs\n"
    assert (folder / "budget (2).md").read_text() == "food 300\n"


def test_an_unreadable_file_history_does_not_stop_a_move(app, monkeypatch):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")

    def broken():
        raise sqlite3.DatabaseError("file is not a database")

    monkeypatch.setattr(file_history, "store", broken)
    app.move("c1", "p1")
    assert (app.folder("project-p1") / "a.md").read_text() == "1\n"


def test_another_accounts_chat_with_the_same_ids_is_left_alone(app):
    def setup():
        app.project("p1")
        app.chat("c1")
        app.edit("c1", "a.md", f"{current_account_id()}\n")

    def move():
        with moved_chats.files_follow("c1", "p1"):
            studio_db.update_chat_thread("c1", {"projectId": "p1"})

    def moved():
        copy = app.folder("project-p1") / "a.md"
        return copy.read_text() if copy.exists() else None

    alice = AccountContext("a" * 32, "alice")
    setup()
    run_as(alice, setup)
    move()
    assert (moved(), run_as(alice, moved)) == (f"{current_account_id()}\n", None)
    run_as(alice, move)
    assert run_as(alice, moved) == f"{alice.account_id}\n"


def test_deleting_the_chat_forgets_what_it_moved(app):
    app.project("p1")
    app.chat("c1")
    app.edit("c1", "a.md", "1\n")
    app.move("c1", "p1")
    assert file_history.store().moved_files("c1", "c1")
    app.client.request("DELETE", "/api/chat/threads", json = {"ids": ["c1"]})
    assert not file_history.store().moved_files("c1", "c1")
    assert (app.folder("project-p1") / "a.md").exists()
