# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Thread settings snapshot: rebuilt writers must keep it, listings omit it, forks inherit it."""

import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from routes.chat_history import (  # noqa: E402
    ChatThread,
    ChatThreadPatch,
    ChatThreadSettings,
    _settings_write_from_patch,
    readable_thread_settings,
    thread_from_row,
)
from storage import studio_db  # noqa: E402
from utils.paths import studio_db_path  # noqa: E402

SETTINGS = {
    "toolsEnabled": True,
    "codeToolsEnabled": False,
    "deepResearchEnabled": False,
    "permissionMode": "auto",
    "fullAccess": True,
    "sandboxLevel": "low",
    "skillsOn": True,
    "skillOverrides": {"alpha-skill": False, "skill-creator": True},
    "ragEnabled": True,
    "ragSource": {"type": "kb", "kbId": "notes"},
    "ragMode": "dense",
    "ragTopK": 12,
    "ragAutoInject": "on",
    "ragAutoInjectMinScore": 0.42,
    "reasoningEnabled": True,
    "reasoningEffort": "high",
    "preserveThinking": True,
    "fastMode": True,
    "temperature": 0.7,
    "temperatureEdited": True,
    "topPEdited": False,
}


def _reset_studio_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())


def _thread(thread_id: str = "thread-1", **extra) -> dict:
    return {
        "id": thread_id,
        "title": "Test Chat",
        "modelType": "base",
        "modelId": "test-model",
        "pairId": None,
        "archived": False,
        "createdAt": 1_700_000_000_000,
        **extra,
    }


def test_thread_settings_round_trip():
    settings = ChatThreadSettings.model_validate(SETTINGS)
    assert settings.model_dump(exclude_unset = True) == SETTINGS


@pytest.mark.parametrize(
    "field, value",
    [
        ("permissionMode", "full"),
        ("fullAccess", "full"),
        ("sandboxLevel", "off"),
        ("sandboxLevel", "medium"),
        ("sandboxLevel", True),
        ("preserveThinking", "yes"),
        ("fastMode", "yes"),
        ("skillsOn", "yes"),
        ("skillsOn", 1),
        ("skillOverrides", "alpha"),
        ("skillOverrides", ["alpha"]),
        ("skillOverrides", {"": True}),
        ("skillOverrides", {"BadName": True}),
        ("skillOverrides", {"bad--name": True}),
        ("skillOverrides", {"-leading": True}),
        ("skillOverrides", {"trailing-": True}),
        ("skillOverrides", {"con": True}),
        ("skillOverrides", {"a" * 65: True}),
        ("skillOverrides", {"valid-skill": "yes"}),
        ("skillOverrides", {"valid-skill": 1}),
        ("ragTopK", 51),
        ("ragAutoInjectMinScore", 1.5),
        ("ragMode", "vector"),
        ("gpuMemoryMode", "manual"),
        ("showCanvasMenuItem", True),
    ],
)
def test_thread_settings_rejects_out_of_contract(field, value):
    with pytest.raises(ValidationError):
        ChatThreadSettings.model_validate({field: value})


@pytest.mark.parametrize("level", ["high", "low"])
def test_thread_settings_accepts_sandbox_level(level):
    settings = ChatThreadSettings.model_validate({"sandboxLevel": level})
    assert settings.sandboxLevel == level
    assert readable_thread_settings({"sandboxLevel": level}) == {"sandboxLevel": level}


def test_thread_settings_drops_invalid_sandbox_level_on_read():
    assert readable_thread_settings({"sandboxLevel": "off", "toolsEnabled": True}) == {
        "toolsEnabled": True,
    }


def test_thread_settings_accepts_and_sanitizes_preserve_thinking_and_fast_mode():
    settings = ChatThreadSettings.model_validate({"preserveThinking": True, "fastMode": False})
    assert settings.preserveThinking is True
    assert settings.fastMode is False
    assert readable_thread_settings(
        {"preserveThinking": "maybe", "fastMode": True, "toolsEnabled": True}
    ) == {"fastMode": True, "toolsEnabled": True}


def test_legacy_thread_without_preserve_thinking_or_fast_mode_reads_cleanly(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(settings = {"reasoningEffort": "medium"}))
    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got is not None
    assert got.model_dump(exclude_unset = True) == {"reasoningEffort": "medium"}
    assert got.preserveThinking is None
    assert got.fastMode is None


def test_thread_settings_survive_a_record_rewrite(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(settings = SETTINGS))

    studio_db.upsert_chat_thread(_thread(title = "Renamed"))

    stored = studio_db.get_chat_thread("thread-1")
    assert stored["title"] == "Renamed"
    assert stored["settings"] == SETTINGS


def test_thread_settings_patch_replaces_the_snapshot(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(settings = SETTINGS))

    replacement = {"toolsEnabled": False, "ragSource": {"type": "thread"}}
    updated = studio_db.update_chat_thread("thread-1", {"settings": replacement})

    assert updated["settings"] == replacement
    assert studio_db.get_chat_thread("thread-1")["settings"] == replacement


def test_thread_listing_leaves_out_the_snapshot(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(settings = SETTINGS))

    listed = studio_db.list_chat_threads()

    assert [row["id"] for row in listed] == ["thread-1"]
    assert "settings" not in listed[0]


def test_thread_without_a_snapshot_reads_back_null(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    assert studio_db.get_chat_thread("thread-1")["settings"] is None


def test_fork_inherits_the_snapshot(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(settings = SETTINGS))
    studio_db.upsert_chat_message(
        {
            "id": "message-1",
            "threadId": "thread-1",
            "parentId": None,
            "role": "user",
            "content": "hello",
            "createdAt": 1_700_000_000_001,
        }
    )

    forked = studio_db.fork_chat_thread(
        source_thread_id = "thread-1",
        branch_message_id = "message-1",
        new_thread_id = "thread-2",
        created_at = 1_700_000_000_002,
        id_factory = lambda: "message-2",
    )

    assert forked is not None
    # Full access was granted to the source chat only.
    expected = {k: v for k, v in SETTINGS.items() if k != "fullAccess"}
    assert studio_db.get_chat_thread("thread-2")["settings"] == expected
    assert studio_db.get_chat_thread("thread-1")["settings"] == SETTINGS


def test_settings_column_is_added_to_an_existing_database(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    # a database created before this change has no settings_json, and the CREATE TABLE in
    # _ensure_schema never runs for it, so only the ALTER keeps thread writes working.
    db_path = Path(studio_db_path())
    db_path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE chat_threads (
                id TEXT NOT NULL PRIMARY KEY,
                title TEXT NOT NULL,
                model_type TEXT NOT NULL,
                model_id TEXT,
                pair_id TEXT,
                archived INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chat_messages (
                id TEXT NOT NULL PRIMARY KEY,
                thread_id TEXT NOT NULL,
                parent_id TEXT,
                role TEXT NOT NULL,
                content_json TEXT NOT NULL,
                attachments_json TEXT,
                metadata_json TEXT,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO chat_threads (id, title, model_type, created_at) VALUES (?, ?, ?, ?)",
            ("thread-1", "Old", "base", 1_700_000_000_000),
        )
        conn.commit()
    finally:
        conn.close()

    assert studio_db.get_chat_thread("thread-1")["settings"] is None
    studio_db.upsert_chat_thread(_thread(settings = SETTINGS))
    assert studio_db.get_chat_thread("thread-1")["settings"] == SETTINGS


# Stored snapshots may come from a newer build; the read is lenient, the wire stays strict.
@pytest.mark.parametrize(
    "stored, expected",
    [
        ({"toolsEnabled": True, "voiceModeEnabled": True}, {"toolsEnabled": True}),
        ({"reasoningEffort": "ultra", "toolsEnabled": True}, {"toolsEnabled": True}),
        ({"ragTopK": 999, "toolsEnabled": True}, {"toolsEnabled": True}),
        (
            {"ragTopK": 999, "reasoningEffort": "ultra", "futureThing": 1, "toolsEnabled": True},
            {"toolsEnabled": True},
        ),
        ({"ragSource": {"type": "web", "url": "x"}, "toolsEnabled": True}, {"toolsEnabled": True}),
        ({"quantumMode": True}, {}),
        ("hello", None),
        ([1, 2, 3], None),
    ],
)
def test_a_snapshot_from_a_newer_build_still_reads(stored, expected):
    thread = thread_from_row(
        {"id": "t", "title": "T", "modelType": "base", "createdAt": 1, "settings": stored},
    )
    if expected is None:
        assert thread.settings is None
    else:
        assert thread.settings is not None
        assert thread.settings.model_dump(exclude_none = True) == expected


def test_the_wire_contract_stays_strict():
    with pytest.raises(ValidationError):
        ChatThreadPatch(settings = {"toolsEnabled": True, "voiceModeEnabled": True})
    with pytest.raises(ValidationError):
        ChatThreadPatch(settings = {"ragTopK": 999})
    with pytest.raises(ValidationError):
        ChatThread(
            id = "t",
            title = "T",
            modelType = "base",
            createdAt = 1,
            settings = {"toolsEnabled": True, "voiceModeEnabled": True},
        )
    with pytest.raises(ValidationError):
        ChatThread(
            id = "t",
            title = "T",
            modelType = "base",
            createdAt = 1,
            settings = {"ragTopK": 999},
        )


def test_an_unreadable_key_does_not_disturb_the_stored_row(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.update_chat_thread("thread-1", {"settings": {"toolsEnabled": True}})
    conn = sqlite3.connect(studio_db_path())
    try:
        conn.execute(
            "UPDATE chat_threads SET settings_json = ? WHERE id = ?",
            ('{"toolsEnabled": true, "voiceModeEnabled": true}', "thread-1"),
        )
        conn.commit()
    finally:
        conn.close()

    row = studio_db.get_chat_thread("thread-1")
    assert thread_from_row(row).settings.toolsEnabled is True

    studio_db.update_chat_thread("thread-1", {"title": "renamed"})
    conn = sqlite3.connect(studio_db_path())
    try:
        raw = conn.execute(
            "SELECT settings_json FROM chat_threads WHERE id = ?", ("thread-1",)
        ).fetchone()[0]
    finally:
        conn.close()
    assert "voiceModeEnabled" in raw


def _raw_settings(thread_id: str = "thread-1") -> str:
    conn = sqlite3.connect(studio_db_path())
    try:
        return conn.execute(
            "SELECT settings_json FROM chat_threads WHERE id = ?", (thread_id,)
        ).fetchone()[0]
    finally:
        conn.close()


def _store_raw(payload: str, thread_id: str = "thread-1") -> None:
    conn = sqlite3.connect(studio_db_path())
    try:
        conn.execute("UPDATE chat_threads SET settings_json = ? WHERE id = ?", (payload, thread_id))
        conn.commit()
    finally:
        conn.close()


def test_a_downgraded_client_cannot_delete_what_it_could_not_read(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    _store_raw('{"toolsEnabled": true, "voiceModeEnabled": true, "ragTopK": 999}')

    served = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert served.toolsEnabled is True
    assert served.ragTopK is None

    patch = {"settings": {"toolsEnabled": False}}
    settings_write = _settings_write_from_patch(patch)
    studio_db.update_chat_thread("thread-1", patch, settings_write = settings_write)

    raw = _raw_settings()
    assert "voiceModeEnabled" in raw
    assert "999" in raw
    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is False


def test_a_merge_touches_only_the_fields_it_names(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.update_chat_thread(
        "thread-1", {"settings": {"toolsEnabled": True, "permissionMode": "ask"}}
    )

    payload = ChatThreadPatch(settingsPatch = {"codeToolsEnabled": True})
    patch = payload.model_dump(exclude_unset = True)
    settings_write = _settings_write_from_patch(patch)
    studio_db.update_chat_thread("thread-1", patch, settings_write = settings_write)

    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got.codeToolsEnabled is True
    assert got.toolsEnabled is True
    assert got.permissionMode == "ask"


def test_a_merge_also_spares_an_unreadable_key(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    _store_raw('{"toolsEnabled": true, "voiceModeEnabled": true}')

    payload = ChatThreadPatch(settingsPatch = {"toolsEnabled": False})
    patch = payload.model_dump(exclude_unset = True)
    settings_write = _settings_write_from_patch(patch)
    studio_db.update_chat_thread("thread-1", patch, settings_write = settings_write)

    assert "voiceModeEnabled" in _raw_settings()
    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is False


def test_clearing_still_clears_the_whole_column(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    _store_raw('{"toolsEnabled": true, "voiceModeEnabled": true}')

    patch = {"settings": None}
    settings_write = _settings_write_from_patch(patch)
    studio_db.update_chat_thread("thread-1", patch, settings_write = settings_write)

    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings is None
    assert _raw_settings() in (None, "", "null")


def test_a_merge_of_nothing_leaves_the_row_alone(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.update_chat_thread("thread-1", {"settings": {"toolsEnabled": True}})

    patch = {"title": "renamed", "settingsPatch": None}
    settings_write = _settings_write_from_patch(patch)
    studio_db.update_chat_thread("thread-1", patch, settings_write = settings_write)
    assert "settings" not in patch
    studio_db.update_chat_thread("thread-1", patch)

    got = thread_from_row(studio_db.get_chat_thread("thread-1"))
    assert got.title == "renamed"
    assert got.settings.toolsEnabled is True


def test_a_merge_is_still_held_to_the_contract():
    with pytest.raises(ValidationError):
        ChatThreadPatch(settingsPatch = {"voiceModeEnabled": True})
    with pytest.raises(ValidationError):
        ChatThreadPatch(settingsPatch = {"ragTopK": 999})


def test_an_older_write_cannot_overtake_a_newer_one(tmp_path, monkeypatch):
    # The tab-close beacon can deliver a PATCH after a newer one; no abort reaches it.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": True}, seq = 200, writer = "tab-a"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": False}, seq = 100, writer = "tab-a"
    )

    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got.toolsEnabled is True


def test_the_same_seq_is_not_applied_twice(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": True}, seq = 500, writer = "tab-a"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": False}, seq = 500, writer = "tab-a"
    )

    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is True


def test_a_write_without_a_seq_still_applies(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": True}, seq = 900, writer = "tab-a"
    )
    studio_db.write_chat_thread_settings("thread-1", replace = {"toolsEnabled": False})

    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is False


def test_two_merges_of_different_fields_both_survive(tmp_path, monkeypatch):
    # Two tabs, each knowing only its own field. Read-merge-write has to be one
    # transaction or the second one's stale read erases the first one's field.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings("thread-1", merge = {"toolsEnabled": True})
    studio_db.write_chat_thread_settings("thread-1", merge = {"codeToolsEnabled": True})

    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got.toolsEnabled is True
    assert got.codeToolsEnabled is True


def test_the_watermark_column_is_added_to_an_existing_database(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    conn = sqlite3.connect(studio_db_path())
    try:
        conn.execute("ALTER TABLE chat_threads DROP COLUMN settings_seqs")
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(studio_db, "_schema_ready", set())

    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": True}, seq = 1, writer = "tab-a"
    )
    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is True


def test_two_browsers_are_never_ordered_against_each_other(tmp_path, monkeypatch):
    # seq is per client; comparing across machines would silently refuse edits.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": True}, seq = 9_000, writer = "laptop"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", replace = {"toolsEnabled": False}, seq = 12, writer = "desktop"
    )

    assert thread_from_row(studio_db.get_chat_thread("thread-1")).settings.toolsEnabled is False


def test_a_failed_precondition_does_not_commit_the_settings(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.update_chat_thread("thread-1", {"settings": {"toolsEnabled": True}})

    with pytest.raises(studio_db.ChatThreadPreconditionFailed):
        studio_db.update_chat_thread(
            "thread-1",
            {"title": "renamed"},
            expected_title = "Not The Current Title",
            settings_write = {"replace": {"toolsEnabled": False}},
        )

    got = thread_from_row(studio_db.get_chat_thread("thread-1"))
    assert got.title == "Test Chat"
    assert got.settings.toolsEnabled is True


def test_settings_and_a_passing_guard_both_land(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.update_chat_thread(
        "thread-1",
        {"title": "renamed"},
        expected_title = "Test Chat",
        settings_write = {"replace": {"toolsEnabled": True}},
    )

    got = thread_from_row(studio_db.get_chat_thread("thread-1"))
    assert got.title == "renamed"
    assert got.settings.toolsEnabled is True


def test_another_tab_writing_does_not_clear_a_writer_watermark(tmp_path, monkeypatch):
    # A's older request after B's write must still be compared against A's own watermark.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())

    studio_db.write_chat_thread_settings(
        "thread-1", merge = {"toolsEnabled": True}, seq = 5, writer = "tab-a"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", merge = {"codeToolsEnabled": True}, seq = 1, writer = "tab-b"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", merge = {"toolsEnabled": False}, seq = 2, writer = "tab-a"
    )

    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got.toolsEnabled is True
    assert got.codeToolsEnabled is True


def test_watermarks_do_not_grow_without_bound(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    for i in range(studio_db._MAX_SETTINGS_WRITERS + 10):
        studio_db.write_chat_thread_settings(
            "thread-1", merge = {"toolsEnabled": True}, seq = i + 1, writer = f"tab-{i}"
        )

    conn = sqlite3.connect(studio_db_path())
    try:
        raw = conn.execute(
            "SELECT settings_seqs FROM chat_threads WHERE id = ?", ("thread-1",)
        ).fetchone()[0]
    finally:
        conn.close()
    import json as _json

    assert len(_json.loads(raw)) <= studio_db._MAX_SETTINGS_WRITERS


def test_the_newest_writer_is_not_the_first_evicted(tmp_path, monkeypatch):
    # Counters start at 1 per session, so evicting by counter drops the newest tab.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    for i in range(studio_db._MAX_SETTINGS_WRITERS):
        studio_db.write_chat_thread_settings(
            "thread-1", merge = {"toolsEnabled": True}, seq = 500 + i, writer = f"old-{i}"
        )
    studio_db.write_chat_thread_settings(
        "thread-1", merge = {"toolsEnabled": False}, seq = 1, writer = "fresh"
    )
    studio_db.write_chat_thread_settings(
        "thread-1", merge = {"toolsEnabled": True}, seq = 1, writer = "fresh"
    )

    got = thread_from_row(studio_db.get_chat_thread("thread-1")).settings
    assert got.toolsEnabled is False


def test_sampling_params_are_part_of_the_snapshot():
    """The reported gap: a chat's system prompt and sampling did not travel with it."""
    settings = ChatThreadSettings.model_validate(
        {
            "temperature": 0.2,
            "topP": 0.85,
            "topK": 40,
            "minP": 0.02,
            "repetitionPenalty": 1.1,
            "presencePenalty": 0.5,
            "systemPrompt": "You are a terse reviewer.",
            "systemVariables": "name=Ada",
        }
    )
    assert settings.temperature == 0.2
    assert settings.systemPrompt == "You are a terse reviewer."
    assert settings.systemVariables == "name=Ada"


@pytest.mark.parametrize(
    "field, inside, outside",
    [
        ("temperature", 2, 2.5),
        ("temperature", 0, -0.1),
        ("topP", 1, 1.5),
        ("topK", 100, 101),
        # -1 disables top-k; the floor is below it, not at zero.
        ("topK", -1, -2),
        ("minP", 0, -1),
        ("repetitionPenalty", 1, 0.5),
        ("presencePenalty", 2, 3),
    ],
)
def test_sampling_params_take_the_slider_range_and_no_more(field, inside, outside):
    """Both halves: extra="forbid" alone would refuse the out-of-range value too."""
    assert getattr(ChatThreadSettings.model_validate({field: inside}), field) == inside
    with pytest.raises(ValidationError):
        ChatThreadSettings.model_validate({field: outside})


def test_the_disabled_top_k_value_round_trips():
    """top-k -1 (disabled) must be storable, since ChatCompletionRequest allows it."""
    assert ChatThreadSettings.model_validate({"topK": -1}).topK == -1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_sampling_params_refuse_nan_and_infinity(bad):
    """Stored bare, these parse back in Python but are not valid JSON for anything else."""
    assert ChatThreadSettings.model_validate({"temperature": 0.5}).temperature == 0.5
    with pytest.raises(ValidationError):
        ChatThreadSettings.model_validate({"temperature": bad})


def test_a_long_system_prompt_is_stored_whole():
    """Truncating would silently change what the chat runs with."""
    prompt = "x" * 20_000
    settings = ChatThreadSettings.model_validate({"systemPrompt": prompt})
    assert settings.systemPrompt == prompt


def test_an_older_build_drops_only_the_sampling_it_cannot_read():
    """readable_thread_settings keeps the rest of a snapshot a newer build wrote."""
    from routes.chat_history import readable_thread_settings

    kept = readable_thread_settings(
        {"toolsEnabled": True, "temperature": 0.3, "somethingNewer": "?"}
    )
    assert kept == {"toolsEnabled": True, "temperature": 0.3}


def test_a_chat_carries_its_own_sampling_seed():
    """The seed sits with the sliders the snapshot already carries, so without it a pin
    taken in one chat fixes the draw for every other chat on the same model."""
    assert ChatThreadSettings.model_validate({"seed": 3407}).seed == 3407
    assert ChatThreadSettings.model_validate({"seed": 0}).seed == 0
    assert ChatThreadSettings.model_validate({"seed": 2**32 - 2}).seed == 2**32 - 2


@pytest.mark.parametrize(
    "seed",
    [
        # bool subclasses int, so lax mode would store either as a pin the user never set.
        True,
        False,
        -1,
        2**32 - 1,  # llama.cpp's "draw one" sentinel, not a value a pin can name.
        2**32,
        1.5,
    ],
)
def test_a_thread_seed_takes_the_same_range_as_the_installation_copy(seed):
    with pytest.raises(ValidationError):
        ChatThreadSettings.model_validate({"seed": seed})


def test_a_cleared_seed_stays_in_the_stored_snapshot():
    """null means cleared, not absent; dropping the key would revive the installation pin."""
    assert readable_thread_settings({"seed": None}) == {"seed": None}
    assert ChatThreadSettings.model_validate({"seed": None}).seed is None


def _thread_row(settings):
    row = {"id": "thread-1", "modelType": "base", "createdAt": 0}
    return row if settings is None else {**row, "settings": settings}


@pytest.mark.parametrize(
    "stored, expected",
    [
        ({"temperature": 0.3}, {"temperature": 0.3}),
        ({"temperature": 0.3, "seed": None}, {"temperature": 0.3, "seed": None}),
        ({"temperature": 0.3, "seed": 3407}, {"temperature": 0.3, "seed": 3407}),
    ],
)
def test_the_response_says_absent_for_a_key_the_snapshot_never_held(stored, expected):
    """Unset fields dump as null, so a pre-seed snapshot must read as absent, not as cleared."""
    app = FastAPI()

    @app.get("/thread", response_model = ChatThread)
    def _read():
        return thread_from_row(_thread_row(stored))

    with TestClient(app) as client:
        assert client.get("/thread").json()["settings"] == expected


@pytest.mark.parametrize("modified_at", [None, 1_700_000_000_100])
@pytest.mark.parametrize("comparison", [False, True])
def test_regenerate_title_preserves_each_threads_recency(
    tmp_path, monkeypatch, modified_at, comparison
):
    from routes.chat_history import patch_thread

    _reset_studio_db(tmp_path, monkeypatch)
    ids = ["left", "right"] if comparison else ["single"]
    for index, thread_id in enumerate(ids):
        studio_db.upsert_chat_thread(
            _thread(
                thread_id,
                title = f"Old title {index}",
                pairId = "pair" if comparison else None,
                updatedAt = 1_700_000_001_000 + index,
            )
        )
        with sqlite3.connect(studio_db_path()) as conn:
            conn.execute(
                "UPDATE chat_threads SET modified_at = ? WHERE id = ?", (modified_at, thread_id)
            )
        before = studio_db.get_chat_thread(thread_id)
        saved = patch_thread(
            thread_id,
            ChatThreadPatch(
                title = "Generated title",
                expectedTitle = before["title"],
                preserveTitleModifiedAt = True,
            ),
            current_subject = "test",
        )
        assert saved.title == "Generated title"
        after = studio_db.get_chat_thread(thread_id)
        for field in ("createdAt", "updatedAt", "modifiedAt"):
            assert after[field] == before[field]


def test_regenerated_title_keeps_new_activity_and_manual_rename_guard(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from routes.chat_history import patch_thread

    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(updatedAt = 1_700_000_001_000))
    # New activity lands while generation is pending. Never restore a timestamp from the client.
    studio_db.update_chat_thread("thread-1", {"updatedAt": 1_700_000_002_000})
    patch_thread(
        "thread-1",
        ChatThreadPatch(
            title = "Generated title",
            expectedTitle = "Test Chat",
            preserveTitleModifiedAt = True,
        ),
        current_subject = "test",
    )
    assert studio_db.get_chat_thread("thread-1")["updatedAt"] == 1_700_000_002_000

    patch_thread("thread-1", ChatThreadPatch(title = "Manual rename"), current_subject = "test")
    before = studio_db.get_chat_thread("thread-1")
    assert before["modifiedAt"] is not None
    with pytest.raises(HTTPException) as error:
        patch_thread(
            "thread-1",
            ChatThreadPatch(
                title = "Stale generated title",
                expectedTitle = "Generated title",
                preserveTitleModifiedAt = True,
            ),
            current_subject = "test",
        )
    assert error.value.status_code == 409
    assert studio_db.get_chat_thread("thread-1") == before


def test_preserving_title_recency_does_not_suppress_other_edits(tmp_path, monkeypatch):
    from routes.chat_history import patch_thread

    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    patch_thread(
        "thread-1",
        ChatThreadPatch(
            title = "Generated title",
            archived = True,
            preserveTitleModifiedAt = True,
        ),
        current_subject = "test",
    )
    saved = studio_db.get_chat_thread("thread-1")
    assert saved["archived"] is True
    assert saved["modifiedAt"] is not None


def test_skill_overrides_strict_bounds_lenient_read_and_fork_inheritance(tmp_path, monkeypatch):
    from core.inference.skills import MAX_SKILL_OVERRIDES
    from routes.chat_history import patch_thread

    too_many = {f"skill-{i}": bool(i % 2) for i in range(MAX_SKILL_OVERRIDES + 1)}
    with pytest.raises(ValidationError):
        ChatThreadSettings.model_validate({"skillOverrides": too_many})

    # Null skillsOn ("unset") and empty skillOverrides ("cleared") survive model_dump(exclude_unset=True).
    cleared = ChatThreadSettings.model_validate({"skillsOn": None, "skillOverrides": {}})
    assert cleared.model_dump(exclude_unset = True) == {
        "skillsOn": None,
        "skillOverrides": {},
    }

    # Lenient read strips only bad entries while preserving valid ones and capping cleanly.
    repaired = readable_thread_settings(
        {
            "toolsEnabled": True,
            "skillsOn": False,
            "skillOverrides": {
                "good-skill": True,
                "con": False,
                "BadUpper": True,
                "double--dash": True,
                "non-bool": 1,
            },
        }
    )
    assert repaired == {
        "toolsEnabled": True,
        "skillsOn": False,
        "skillOverrides": {"good-skill": True},
    }

    oversized_repaired = readable_thread_settings({"skillOverrides": too_many})
    assert oversized_repaired is not None
    assert len(oversized_repaired["skillOverrides"]) == MAX_SKILL_OVERRIDES

    # Forking a thread inherits both skillsOn and skillOverrides onto the forked child.
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(thread_id = "parent"))
    studio_db.upsert_chat_message(
        {
            "id": "msg-1",
            "threadId": "parent",
            "parentId": None,
            "role": "user",
            "content": [{"type": "text", "text": "hi"}],
            "createdAt": 1_700_000_000_001,
        }
    )
    patch_thread(
        "parent",
        ChatThreadPatch(
            settings = ChatThreadSettings(
                skillsOn = True,
                skillOverrides = {"custom-skill": False, "skill-creator": True},
            )
        ),
        current_subject = "owner",
    )
    forked = studio_db.fork_chat_thread(
        source_thread_id = "parent",
        branch_message_id = "msg-1",
        new_thread_id = "child",
        created_at = 1_700_000_000_002,
        id_factory = lambda: "msg-2",
    )
    assert forked is not None
    child_row = studio_db.get_chat_thread("child")
    assert child_row["settings"] == {
        "skillsOn": True,
        "skillOverrides": {"custom-skill": False, "skill-creator": True},
    }
