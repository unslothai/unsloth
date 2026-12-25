# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The one-time move of remembered Qwen sampling to the model card's thinking defaults."""

import sqlite3
from contextlib import closing

import pytest

from storage import studio_db
from storage.qwen_thinking_defaults import _DONE_KEY, _OLD_DEFAULTS
from utils.model_sampling_defaults import MODEL_SAMPLING_DEFAULTS_SETTING_KEY

SMALL = "unsloth/Qwen3.5-9B-GGUF"
MID = "unsloth/Qwen3.6-27B-GGUF"
OLD = {**_OLD_DEFAULTS, "maxTokens": 4096}


@pytest.fixture(autouse = True)
def _fresh_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    studio_db.close_wal_keeper()
    studio_db.reset_schema_state_for_tests()
    yield
    studio_db.close_wal_keeper()
    studio_db.reset_schema_state_for_tests()


def _sql(statement, *args):
    with closing(studio_db.get_connection()) as conn:
        conn.execute(statement, args)
        conn.commit()


def _restart():
    studio_db.reset_schema_state_for_tests()
    return studio_db.list_chat_settings()["inferenceParamsByModel"]


def _upgrade(
    rows,
    saved = None,
    **chat,
):
    """Rows an older Studio left, read by this one."""
    studio_db.upsert_chat_settings({"inferenceParamsByModel": rows, **chat})
    if saved is not None:
        studio_db.upsert_app_settings({MODEL_SAMPLING_DEFAULTS_SETTING_KEY: saved})
    _sql("DELETE FROM app_settings WHERE key = ?", _DONE_KEY)
    return _restart()


def test_untouched_rows_move_to_the_model_card():
    external = "external::p1::unsloth%2FQwen3.8-27B"
    keep = {
        "unsloth/Qwen3-8B-GGUF": OLD,
        "unsloth/Qwen4-35B-A3B-GGUF": OLD,
        "unsloth/Qwen3.5-4B-GGUF": {**OLD, "topK": 40},
        "unsloth/Qwen3.6-35B-A3B-GGUF": {"temperature": 0.6},
    }
    rows = _upgrade(
        {SMALL: OLD, MID: OLD, "unsloth/Qwen3.5-397B-A17B-GGUF": OLD, external: OLD, **keep}
    )
    assert rows == {
        SMALL: {**OLD, "temperature": 1.0},
        MID: {**OLD, "temperature": 1.0, "presencePenalty": 0.0},
        "unsloth/Qwen3.5-397B-A17B-GGUF": {**OLD, "presencePenalty": 0.0},
        external: {**OLD, "temperature": 1.0, "presencePenalty": 0.0},
        **keep,
    }


def test_a_second_start_keeps_the_old_values_the_user_set_since():
    assert _upgrade({SMALL: OLD})[SMALL]["temperature"] == 1.0
    studio_db.upsert_chat_settings_merge(
        {"inferenceParamsByModel": {SMALL: {"temperature": 0.6}, MID: OLD}}
    )
    assert _restart() == {SMALL: OLD, MID: OLD}


def test_a_new_install_never_moves_a_row():
    studio_db.list_chat_settings()
    studio_db.upsert_chat_settings({"inferenceParamsByModel": {SMALL: OLD}})
    assert _restart() == {SMALL: OLD}


@pytest.mark.parametrize("key", [MID, MID.lower()])
def test_values_saved_for_the_model_stay(key):
    rows = _upgrade({MID: OLD}, saved = {key: {"temperature": 0.6}})
    assert rows[MID] == {**OLD, "presencePenalty": 0.0}


@pytest.mark.parametrize(
    "chat, moved",
    [
        (
            {"activePresetSource": "modified", "presetEditedKeys": {"temperature": True}},
            {"presencePenalty": 0.0},
        ),
        (
            {"activePresetSource": "modified", "presetEditedKeys": {}},
            {"temperature": 1.0, "presencePenalty": 0.0},
        ),
        ({"activePresetSource": "modified", "presetEditedKeys": {}, "activePreset": "Mine"}, {}),
    ],
)
def test_sliders_the_user_moved_stay(chat, moved):
    assert _upgrade({MID: OLD}, **chat)[MID] == {**OLD, **moved}


@pytest.mark.parametrize(
    "table, key",
    [
        ("app_settings", MODEL_SAMPLING_DEFAULTS_SETTING_KEY),
        ("chat_settings", "presetEditedKeys"),
    ],
)
def test_an_unreadable_setting_changes_nothing(table, key):
    studio_db.upsert_chat_settings({"inferenceParamsByModel": {MID: OLD}})
    _sql(
        f"INSERT OR REPLACE INTO {table} (key, value_json, updated_at) VALUES (?, '{{bad', '')", key
    )
    _sql("DELETE FROM app_settings WHERE key = ?", _DONE_KEY)
    assert _restart() == {MID: OLD}


def test_a_failed_upgrade_leaves_no_marker():
    """Marker and rows commit together: a start that dies half way is repeated."""
    studio_db.upsert_chat_settings({"inferenceParamsByModel": {SMALL: OLD}})
    _sql("DELETE FROM app_settings WHERE key = ?", _DONE_KEY)
    from storage.qwen_thinking_defaults import move_qwen_thinking_defaults

    with closing(sqlite3.connect(studio_db.studio_db_path())) as conn:
        move_qwen_thinking_defaults(conn)
        conn.rollback()
    assert _restart()[SMALL]["temperature"] == 1.0
