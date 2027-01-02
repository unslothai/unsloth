# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core import chat_memory  # noqa: E402
from models.inference import ChatCompletionRequest, ChatCountTokensRequest, ChatMessage  # noqa: E402
from storage import studio_db  # noqa: E402


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_MEMORY_MAX_BYTES", raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_app_settings({"learned_memory_enabled": True})
    for thread_id in ("chat-a", "chat-b"):
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": thread_id,
                "modelType": "base",
                "modelId": "test-model",
                "pairId": None,
                "archived": False,
                "createdAt": 1_700_000_000_000,
            }
        )
    chat_memory._snapshot.set(None)


def _system_prompt(thread_id, question = "What do you remember about me?"):
    payload = ChatCompletionRequest(
        model = "test",
        thread_id = thread_id,
        messages = [
            ChatMessage(role = "system", content = "You are helpful."),
            ChatMessage(role = "user", content = question),
        ],
    )
    chat_memory.apply_to_request(payload, 131072)
    return payload.messages[0].content


def _save_from(thread_id, key, value):
    chat_memory.offer(thread_id)
    result = chat_memory.execute({"scope": "personal", "key": key, "value": value}, thread_id)
    assert result.startswith("Memory updated"), result


@pytest.mark.parametrize("ranked", [True, False])
def test_a_fact_saved_in_another_chat_keeps_this_system_prompt(studio, ranked):
    studio_db.upsert_app_settings({"memory_retrieval_enabled": ranked})
    question = "What do you remember about me?" if ranked else "Summarise the long document."
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    before = _system_prompt("chat-a", question)
    assert "Neovim" in before
    saving_chat = _system_prompt("chat-b", question)

    _save_from("chat-b", "units", "You use metric units.")

    assert _system_prompt("chat-a", question) == before
    assert _system_prompt("chat-b", question) == saving_chat
    studio_db.upsert_chat_thread(
        {
            "id": "chat-c",
            "title": "chat-c",
            "modelType": "base",
            "modelId": "test-model",
            "pairId": None,
            "archived": False,
            "createdAt": 1_700_000_000_001,
        }
    )
    fresh = _system_prompt("chat-c", question)
    assert "Neovim" in fresh and "metric" in fresh


def test_the_preview_lists_the_facts_the_chat_is_sent(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    _system_prompt("chat-a")
    chat_memory.update(None, "units", "You use metric units.", 1)
    preview = chat_memory.context("chat-a", 131072)
    assert [fact["key"] for fact in preview["facts"]] == ["editor"]


@pytest.mark.parametrize("count", [False, True])
def test_preview_does_not_freeze_a_chat_before_its_first_request(studio, count):
    if count:
        request = ChatCountTokensRequest(thread_id = "chat-a", messages = [])
        chat_memory.apply_to_request(request, 131072)
    else:
        chat_memory.context("chat-a", 131072)
    chat_memory.update(None, "editor", "Neovim", 0)
    assert "Neovim" in _system_prompt("chat-a")


def test_an_empty_prompt_stays_empty_after_the_first_save(studio):
    before = _system_prompt("chat-a")
    _system_prompt("chat-b")
    _save_from("chat-b", "editor", "Neovim")
    assert _system_prompt("chat-a") == before


@pytest.mark.parametrize("clear", [False, True])
def test_other_projects_do_not_refresh_this_chat(studio, clear):
    for project in ("one", "two"):
        studio_db.upsert_chat_project(
            dict(id = project, name = project, archived = False, createdAt = 1, updatedAt = 1)
        )
        chat_memory.update(project, "language", "Python", 0)
    studio_db.upsert_chat_thread({**studio_db.get_chat_thread("chat-a"), "projectId": "one"})
    before = _system_prompt("chat-a")
    chat_memory.update(None, "editor", "Neovim", 0)
    if clear:
        chat_memory.clear("two", 1)
    else:
        chat_memory.update("two", "language", "Rust", 1)
    assert _system_prompt("chat-a") == before


@pytest.mark.parametrize("change", ["edit", "forget"])
def test_an_edited_or_forgotten_fact_leaves_the_prompt_at_once(studio, change):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    chat_memory.update(None, "units", "You use metric units.", 1)
    assert "Neovim" in _system_prompt("chat-a")

    if change == "edit":
        chat_memory.update(None, "editor", "You prefer Emacs.", 2)
    else:
        chat_memory.update(None, "editor", None, 2)

    after = _system_prompt("chat-a")
    assert "Neovim" not in after
    assert ("Emacs" in after) is (change == "edit")
    assert "metric" in after


def test_cleared_memory_leaves_the_prompt_at_once(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    assert "Neovim" in _system_prompt("chat-a")
    chat_memory.clear(None, 1)
    assert "remembered_facts" not in _system_prompt("chat-a")


def test_a_fork_keeps_the_facts_of_its_source_chat(studio):
    studio_db.upsert_chat_message(
        {
            "id": "message-1",
            "threadId": "chat-a",
            "parentId": None,
            "role": "user",
            "content": "hello",
            "createdAt": 1_700_000_000_001,
        }
    )
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    source = _system_prompt("chat-a")
    chat_memory.update(None, "units", "You use metric units.", 1)

    studio_db.fork_chat_thread(
        source_thread_id = "chat-a",
        branch_message_id = "message-1",
        new_thread_id = "chat-fork",
        created_at = 1_700_000_000_002,
        id_factory = lambda: "message-2",
    )

    assert _system_prompt("chat-fork") == source


def test_a_deleted_chat_takes_its_snapshot_with_it(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    _system_prompt("chat-a")
    assert chat_memory._load_snapshot("chat-a") is not None
    studio_db.delete_chat_threads(["chat-a"])
    assert chat_memory._load_snapshot("chat-a") is None


def test_a_smaller_window_takes_a_snapshot_that_fits(studio):
    revision = 0
    for i in range(8):
        revision = chat_memory.update(None, "fact_" + str(i), "x" * 100, revision)
    wide = chat_memory.context("chat-a", 131072, persist = True)
    assert wide["omitted"] == 0
    narrow = chat_memory.context("chat-a", 4096, persist = True)
    assert len(narrow["text"].encode()) <= 4096 // 16 and narrow["omitted"] > 0
    assert chat_memory.context("chat-a", 131072)["omitted"] == 0


def test_snapshot_does_not_duplicate_saved_facts(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    _system_prompt("chat-a")
    kept = chat_memory._load_snapshot("chat-a")
    assert kept and "Neovim" not in json.dumps(kept) and "editor" not in json.dumps(kept)


def test_a_chat_moved_to_another_project_reads_its_facts(studio):
    for project_id in ("p1", "p2"):
        studio_db.upsert_chat_project(
            {
                "id": project_id,
                "name": project_id,
                "archived": False,
                "createdAt": 1,
                "updatedAt": 1,
            }
        )
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    chat_memory.update("p2", "database", "This project uses PostgreSQL.", 0)
    thread = studio_db.get_chat_thread("chat-a")
    studio_db.upsert_chat_thread({**thread, "projectId": "p1"})
    assert "PostgreSQL" not in _system_prompt("chat-a")

    studio_db.upsert_chat_thread({**thread, "projectId": "p2"})
    assert "PostgreSQL" in _system_prompt("chat-a")


def test_ranked_recall_rechecks_the_query_and_live_consent(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    assert "Neovim" in _system_prompt("chat-a", "Which editor?")
    question = "Summarise the long document."
    assert "Neovim" not in _system_prompt("chat-a", question)
    assert not chat_memory.context("chat-a", 131072)["facts"]
    assert "Neovim" in _system_prompt("chat-a")
    studio_db.upsert_app_settings({"memory_disabled:chat-a": True})
    assert "Neovim" not in _system_prompt("chat-a")


def test_ranked_recall_uses_the_latest_multipart_question(studio):
    chat_memory.update(None, "editor", "You prefer Neovim.", 0)
    chat_memory.update(None, "drink", "You drink tea.", 1)
    request = ChatCompletionRequest(
        model = "test",
        thread_id = "chat-a",
        messages = [
            ChatMessage(role = "user", content = "Which drink?"),
            ChatMessage(role = "assistant", content = "Tea."),
            ChatMessage(
                role = "user",
                content = [
                    {"type": "text", "text": "Which"},
                    {"type": "image_url", "image_url": {"url": "https://example.org/tea.png"}},
                    {"type": "text", "text": "editor?"},
                ],
            ),
        ],
    )
    text = chat_memory.apply_to_request(request, 131072)
    assert "Neovim" in text and "tea" not in text


def test_an_empty_selection_does_not_follow_a_profile_switch(studio):
    from core.memory import store

    _system_prompt("chat-a")
    conn = studio_db.get_connection()
    try:
        store.upsert_profile(conn, "work", "Work")
        store.add(conn, scope = "personal", profile = "work", key = "editor", fact = "Emacs")
        store.bind_profile(conn, subject_type = "thread", subject_id = "chat-a", profile_id = "work")
        conn.commit()
    finally:
        conn.close()
    assert "Emacs" in _system_prompt("chat-a")
