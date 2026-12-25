# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-time move of remembered Qwen3.5 / 3.6 / 3.8 sampling from the old shared thinking defaults to each model card's."""

import json
import sqlite3
from datetime import datetime, timezone
from urllib.parse import unquote

from loggers import get_logger

logger = get_logger(__name__)

_DONE_KEY = "qwen_thinking_defaults_moved"
_OLD_DEFAULTS = {
    "temperature": 0.6,
    "topP": 0.95,
    "topK": 20,
    "minP": 0.0,
    "repetitionPenalty": 1.0,
    "presencePenalty": 1.5,
}
_API_FIELDS = {"temperature": "temperature", "presencePenalty": "presence_penalty"}


def move_qwen_thinking_defaults(conn: sqlite3.Connection) -> None:
    """Runs once per database, before any client reads: a row that matches later was set by the user."""
    if conn.execute("SELECT 1 FROM app_settings WHERE key = ?", (_DONE_KEY,)).fetchone():
        return
    now = datetime.now(timezone.utc).isoformat()
    # The marker takes the write lock, so a second process waits here and then finds it.
    marked = conn.execute(
        "INSERT OR IGNORE INTO app_settings (key, value_json, updated_at) VALUES (?, 'true', ?)",
        (_DONE_KEY, now),
    )
    if marked.rowcount == 0:
        return
    try:
        rows = _moved_rows(conn)
    except Exception as exc:
        logger.warning("Kept the saved Qwen sampling: it could not be read (%s)", exc)
        return
    if rows:
        conn.execute(
            "UPDATE chat_settings SET value_json = ?, updated_at = ? WHERE key = 'inferenceParamsByModel'",
            (json.dumps(rows), now),
        )


def _moved_rows(conn: sqlite3.Connection) -> dict | None:
    """Every remembered row with the old defaults moved, or None when none holds them."""
    chat = {
        key: json.loads(value)
        for key, value in conn.execute(
            "SELECT key, value_json FROM chat_settings WHERE key IN "
            "('inferenceParamsByModel', 'activePreset', 'activePresetSource', 'presetEditedKeys')"
        )
    }
    rows = chat.get("inferenceParamsByModel") or {}
    old = [
        model_id
        for model_id, row in rows.items()
        if all(row.get(key) == value for key, value in _OLD_DEFAULTS.items())
    ]
    if not old:
        return None

    from utils.inference.inference_config import qwen3_mode_sampling
    from utils.model_sampling_defaults import MODEL_SAMPLING_DEFAULTS_SETTING_KEY, saved_sampling_in

    stored = conn.execute(
        "SELECT value_json FROM app_settings WHERE key = ?", (MODEL_SAMPLING_DEFAULTS_SETTING_KEY,)
    ).fetchone()
    saved_defaults = json.loads(stored[0]) if stored else None
    held = set()
    if chat.get("activePresetSource") == "modified":
        edited = chat.get("presetEditedKeys") or {}
        own_preset = chat.get("activePreset", "Default") != "Default"
        held = {key for key in _API_FIELDS if own_preset or edited.get(key)}
    moved = False
    for model_id in old:
        # external::<provider>::<encoded id>
        name = (
            unquote(model_id.split("::", 2)[-1]) if model_id.startswith("external::") else model_id
        )
        card = qwen3_mode_sampling(name, True)
        if "presence_penalty" not in card:
            continue
        saved = saved_sampling_in(saved_defaults, model_id)
        for key, field in _API_FIELDS.items():
            if key not in held and field not in saved and rows[model_id][key] != card[field]:
                rows[model_id] = {**rows[model_id], key: card[field]}
                moved = True
    return rows if moved else None
