# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Once a temporary chat is gone, the long tool outputs Studio saved for it go too, and nothing else does."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from core.inference import tools
from routes import chat_history
from state import active_generations
from utils.account_context import AccountContext, run_as

CHAT = "__LOCALID_temp001"
LONG = "row\n" * 5000


@pytest.fixture(autouse = True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    tools._workdirs.clear()
    active_generations.reset_for_tests()
    yield
    tools._workdirs.clear()
    active_generations.reset_for_tests()


def output(chat = CHAT, text = LONG) -> Path:
    workdir = tools.get_sandbox_workdir(chat)
    name, complete = tools._spill_full_output(text, workdir, tools._spill_scope(chat, chat))
    assert name and complete
    return Path(workdir, name)


def ended(*chats) -> list[str]:
    payload = chat_history.TemporaryChatsEnded(ids = list(chats))
    return chat_history.end_temporary_chats(payload, current_subject = "unsloth")["kept"]


def test_the_outputs_and_the_empty_folder_go_and_a_second_time_does_no_harm():
    first, second = output(), output(text = LONG + "more")
    other = output("__LOCALID_other01")
    record = tools._spill_record_path(str(first.parent))
    assert first.is_file() and second.is_file() and os.path.isfile(record)
    assert ended(CHAT) == []
    assert not first.parent.parent.exists() and not os.path.exists(record)
    assert ended(CHAT, CHAT, "never-seen") == []
    assert other.is_file(), "another chat lost its output"


def test_files_of_the_user_and_the_model_stay():
    saved = output()
    workdir = saved.parent.parent
    (workdir / "report.csv").write_text("a,b\n")
    (saved.parent / "notes.txt").write_text("mine")
    lookalike = saved.parent / "0123456789ab.txt"
    lookalike.write_text("same kind of name, not from Studio")
    changed = output(text = LONG + "x")
    changed.write_text("edited by the model")
    assert ended(CHAT) == []
    assert not saved.exists()
    assert (workdir / "report.csv").read_text() == "a,b\n"
    assert (saved.parent / "notes.txt").read_text() == "mine"
    assert lookalike.is_file() and changed.read_text() == "edited by the model"


def test_the_next_output_after_a_partial_cleaning_is_saved_and_removed_again():
    saved = output()
    (saved.parent.parent / "report.csv").write_text("a,b\n")
    assert ended(CHAT) == [] and not saved.parent.exists()
    again = output()
    assert again.is_file()
    assert ended(CHAT) == [] and not again.exists()


def test_a_saved_chat_keeps_everything():
    saved = output()
    row = chat_history.ChatThread(id = CHAT, title = "Kept", modelType = "base", createdAt = 1)
    chat_history.save_thread(row, current_subject = "unsloth")
    assert ended(CHAT) == []
    assert saved.is_file()


def test_nothing_goes_when_the_chat_list_cannot_be_read(monkeypatch):
    saved = output()

    def broken(_thread_id):
        raise OSError("database is locked")

    monkeypatch.setattr(chat_history, "get_chat_thread", broken)
    with pytest.raises(OSError):
        ended(CHAT)
    assert saved.is_file()


def test_a_reply_or_tool_still_running_keeps_the_outputs_until_it_ends():
    saved = output()
    with active_generations.ActiveGeneration(threading.Event(), thread_id = CHAT):
        assert ended(CHAT) == [CHAT]
    with tools._session_in_flight(CHAT):
        assert ended(CHAT) == [CHAT]
    assert saved.is_file()
    assert ended(CHAT) == [] and not saved.exists()


def test_a_tool_that_starts_during_the_cleaning_leaves_nothing_behind(monkeypatch):
    first, late = output(), []
    resolve, owned, digest = (
        tools.resolve_sandbox_workdir,
        tools._owned_by_session,
        tools._digest_and_head,
    )
    resolved, writing, cleaned = threading.Event(), threading.Event(), threading.Event()

    def tool():
        with tools._session_in_flight(CHAT):
            late.append(output(text = LONG + "late"))

    worker = threading.Thread(target = tool)

    def resolving(session_id):
        workdir = resolve(session_id)
        resolved.set()
        return workdir

    def checking(*args):
        if resolved.is_set() and worker.ident is None:
            worker.start()
            writing.wait(1)
        return owned(*args)

    def midway(*args):
        writing.set()
        cleaned.wait(10)
        return digest(*args)

    with monkeypatch.context() as during:
        during.setattr(tools, "resolve_sandbox_workdir", resolving)
        during.setattr(tools, "_owned_by_session", checking)
        during.setattr(tools, "_digest_and_head", midway)
        ended(CHAT)
        cleaned.set()
        worker.join(10)
    assert late and not first.exists()
    assert ended(CHAT) == [] and not late[0].exists()


def test_a_file_that_cannot_be_deleted_yet_is_kept_for_another_try(monkeypatch):
    saved = output()
    with monkeypatch.context() as locked:
        if os.name == "nt":
            handle = open(saved, encoding = "utf-8")
        else:

            def refuse(*_args, **_kwargs):
                raise PermissionError(13, "in use")

            locked.setattr(tools.os, "rename", refuse)
            handle = None
        try:
            assert ended(CHAT) == [CHAT]
            assert saved.read_text(encoding = "utf-8") == LONG
        finally:
            if handle is not None:
                handle.close()
    assert ended(CHAT) == [] and not saved.exists()


def link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory = target.is_dir())
    except OSError as exc:
        pytest.skip(f"no links here: {exc}")


@pytest.mark.parametrize("what", ["file", "outputs", "chat folder"])
def test_a_link_never_leads_out_of_the_folder(tmp_path, what):
    saved = output()
    outside = tmp_path / "precious"
    outside.mkdir()
    copy = outside / saved.name
    copy.write_text(LONG, encoding = "utf-8", newline = "")
    moved = {"file": saved, "outputs": saved.parent, "chat folder": saved.parent.parent}[what]
    moved.rename(tmp_path / "aside")
    link(moved, copy if what == "file" else outside)
    if what == "chat folder":
        inner = outside / tools._SPILL_DIR
        inner.mkdir()
        copy = copy.rename(inner / copy.name)
    assert ended(CHAT) == []
    assert copy.read_text(encoding = "utf-8") == LONG


@pytest.mark.parametrize(
    "odd", ["..", "../precious", "/etc", "", "nul", "a/b", "x" * 300, "project-p1"]
)
def test_an_odd_chat_name_deletes_nothing(tmp_path, odd):
    saved = output()
    outside = tmp_path / "home" / "precious"
    outside.mkdir()
    (outside / "a.txt").write_text("mine")
    assert ended(odd) == []
    assert saved.is_file() and (outside / "a.txt").is_file()


def test_another_account_with_the_same_chat_name_loses_nothing():
    saved = output()
    account = AccountContext("a" * 32, "alice")
    run_as(account, ended, CHAT)
    assert saved.is_file()
