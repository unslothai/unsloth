# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sqlite3

import pytest
from pydantic import ValidationError

from routes.prompts import PromptEntry
from storage import studio_db

PROMPT = {"id": "p", "name": "Dusk", "text": "a harbour at dusk", "createdAt": 1, "updatedAt": 1}


def test_kind_and_item_survive_an_edit_that_leaves_them_out():
    saved = studio_db.upsert_prompt_entry({**PROMPT, "kind": "image", "itemId": "image:a"})
    assert (saved["kind"], saved["itemId"]) == ("image", "image:a")
    edited = studio_db.upsert_prompt_entry({**PROMPT, "text": "a harbour at dawn"})
    assert edited == {**PROMPT, "text": "a harbour at dawn", "kind": "image", "itemId": "image:a"}
    studio_db.bulk_upsert_prompt_entries([PROMPT])
    assert studio_db.list_prompt_entries() == [{**PROMPT, "kind": "image", "itemId": "image:a"}]


def test_a_chat_prompt_has_neither():
    assert studio_db.upsert_prompt_entry(PromptEntry(**PROMPT).model_dump())["kind"] is None
    with pytest.raises(ValidationError):
        PromptEntry(**PROMPT, kind = "poem")


def test_a_database_from_before_gains_the_columns():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE prompt_entries (id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL,"
        " text TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
    )
    conn.execute("INSERT INTO prompt_entries VALUES ('p', 'Dusk', 'a harbour', 1, 1)")
    studio_db._ensure_schema(conn)
    studio_db._ensure_schema(conn)
    row = conn.execute("SELECT * FROM prompt_entries").fetchone()
    assert (row["text"], row["kind"], row["item_id"]) == ("a harbour", None, None)


def test_a_column_that_another_server_adds_first_does_not_fail_the_start(monkeypatch):
    real, calls = studio_db._ensure_schema, []

    def beaten_once(conn):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("duplicate column name: kind")
        real(conn)

    monkeypatch.setattr(studio_db, "_ensure_schema", beaten_once)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    assert studio_db.list_prompt_entries() == [] and len(calls) == 2
