# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for provider model persistence (unslothai/unsloth#7281)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import storage.providers_db as providers_db


@pytest.fixture()
def isolated_providers_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "studio.db"
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: db_path)
    monkeypatch.setattr(providers_db, "ensure_dir", lambda _path: None)
    providers_db._schema_ready = set()
    yield db_path
    providers_db._schema_ready = set()


def test_create_and_list_provider_models(isolated_providers_db: Path):
    providers_db.create_provider(
        id = "ollama1",
        provider_type = "ollama",
        display_name = "Home Ollama",
        base_url = "http://127.0.0.1:11434",
        models = ["llama3.2", "qwen2.5"],
        available_models = ["llama3.2", "qwen2.5", "mistral"],
    )

    row = providers_db.get_provider("ollama1")
    assert row is not None
    assert row["models"] == ["llama3.2", "qwen2.5"]
    assert row["available_models"] == ["llama3.2", "qwen2.5", "mistral"]

    listed = providers_db.list_providers()
    assert len(listed) == 1
    assert listed[0]["models"] == ["llama3.2", "qwen2.5"]


def test_update_provider_models(isolated_providers_db: Path):
    providers_db.create_provider(
        id = "vllm1",
        provider_type = "vllm",
        display_name = "Remote vLLM",
        base_url = "http://studio-host:8000/v1",
        models = ["meta-llama/Llama-3.2-1B-Instruct"],
        available_models = ["meta-llama/Llama-3.2-1B-Instruct"],
    )

    assert providers_db.update_provider(
        id = "vllm1",
        models = ["meta-llama/Llama-3.2-3B-Instruct"],
        available_models = [
            "meta-llama/Llama-3.2-1B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
        ],
    )

    row = providers_db.get_provider("vllm1")
    assert row is not None
    assert row["models"] == ["meta-llama/Llama-3.2-3B-Instruct"]
    assert row["available_models"] == [
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
    ]


def test_custom_max_output_tokens_round_trip_and_clear(isolated_providers_db: Path):
    providers_db.create_provider(
        id = "custom1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        max_output_tokens = 131072,
    )

    assert providers_db.get_provider("custom1")["max_output_tokens"] == 131072
    assert providers_db.update_provider(id = "custom1", max_output_tokens = None)
    assert providers_db.get_provider("custom1")["max_output_tokens"] is None


def test_existing_provider_rows_migrate_to_unset_override(isolated_providers_db: Path):
    conn = sqlite3.connect(isolated_providers_db)
    conn.execute(
        """
        CREATE TABLE llm_providers (
            id TEXT NOT NULL PRIMARY KEY,
            provider_type TEXT NOT NULL,
            display_name TEXT NOT NULL,
            base_url TEXT NOT NULL,
            is_enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO llm_providers VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("existing", "custom", "Existing", "https://example.com/v1", 1, "now", "now"),
    )
    conn.commit()
    conn.close()

    row = providers_db.get_provider("existing")
    assert row is not None
    assert row["max_output_tokens"] is None
    assert row["request_usage"] is False


def test_custom_request_usage_round_trip(isolated_providers_db: Path):
    providers_db.create_provider(
        id = "custom1",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
    )
    assert providers_db.get_provider("custom1")["request_usage"] is False
    providers_db.create_provider(
        id = "custom2",
        provider_type = "custom",
        display_name = "Custom",
        base_url = "https://example.com/v1",
        request_usage = True,
    )
    assert providers_db.get_provider("custom2")["request_usage"] is True

    assert providers_db.update_provider(id = "custom1", request_usage = True)
    assert providers_db.get_provider("custom1")["request_usage"] is True
    assert providers_db.update_provider(id = "custom1", display_name = "Renamed")
    assert providers_db.get_provider("custom1")["request_usage"] is True
    assert providers_db.update_provider(id = "custom1", request_usage = False)
    assert providers_db.get_provider("custom1")["request_usage"] is False


def test_typed_model_ids_round_trip(isolated_providers_db: Path):
    # Endpoints that list only loaded models: "big" was typed by hand and is loaded right now.
    providers_db.create_provider(
        id = "pocket1",
        provider_type = "custom",
        display_name = "Pocket",
        base_url = "http://pocket.local:8080/v1",
        models = ["small", "big"],
        available_models = ["small", "big"],
        manual_models = ["big"],
    )
    assert providers_db.get_provider("pocket1")["manual_models"] == ["big"]

    assert providers_db.update_provider(id = "pocket1", available_models = ["small"])
    assert providers_db.get_provider("pocket1")["manual_models"] == ["big"]

    assert providers_db.update_provider(id = "pocket1", manual_models = [])
    assert providers_db.get_provider("pocket1")["manual_models"] == []


def test_rows_from_before_typed_model_ids_read_as_none_typed(isolated_providers_db: Path):
    conn = sqlite3.connect(isolated_providers_db)
    conn.execute(
        """
        CREATE TABLE llm_providers (
            id TEXT NOT NULL PRIMARY KEY,
            provider_type TEXT NOT NULL,
            display_name TEXT NOT NULL,
            base_url TEXT NOT NULL,
            is_enabled INTEGER NOT NULL DEFAULT 1,
            models_json TEXT NOT NULL DEFAULT '[]',
            available_models_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO llm_providers VALUES (?, ?, ?, ?, 1, ?, ?, 'now', 'now')",
        ("old", "custom", "Old", "https://example.com/v1", '["a"]', '["a"]'),
    )
    conn.commit()
    conn.close()

    row = providers_db.get_provider("old")
    assert row["models"] == ["a"]
    assert row["manual_models"] == []
    assert providers_db.update_provider(id = "old", manual_models = ["a"])
    assert providers_db.get_provider("old")["manual_models"] == ["a"]


def test_each_field_updates_only_its_own_column(isolated_providers_db: Path):
    providers_db.create_provider(
        id = "p", provider_type = "custom", display_name = "P", base_url = "http://127.0.0.1:1/v1"
    )

    def columns():
        conn = sqlite3.connect(isolated_providers_db)
        conn.row_factory = sqlite3.Row
        try:
            return dict(conn.execute("SELECT * FROM llm_providers WHERE id = 'p'").fetchone())
        finally:
            conn.close()

    optional = [
        ("display_name", "display_name", "Q", "Q"),
        ("base_url", "base_url", "http://127.0.0.1:2/v1", "http://127.0.0.1:2/v1"),
        ("api_type", "api_type", "responses", "responses"),
        ("is_enabled", "is_enabled", False, 0),
        ("models", "models_json", ["a"], '["a"]'),
        ("available_models", "available_models_json", ["a", "b"], '["a", "b"]'),
        ("manual_models", "manual_models_json", ["c"], '["c"]'),
        ("shared", "shared", True, 1),
        ("request_usage", "request_usage", False, 0),
        ("remote_tools_only", "remote_tools_only", True, 1),
        ("hold_mcp_tools", "hold_mcp_tools", True, 1),
    ]
    clearable = [
        ("max_output_tokens", "max_output_tokens", 7, 7),
        ("auto_compact_tokens", "auto_compact_tokens", 8, 8),
        ("first_token_timeout_minutes", "first_token_timeout_minutes", 9, 9),
        ("compaction_mode", "compaction_mode", "auto", "auto"),
        ("auto_compact_percent", "auto_compact_percent", 80, 80),
        (
            "auto_compact_percent_by_model",
            "auto_compact_percent_by_model_json",
            {"a": 70},
            '{"a": 70}',
        ),
        (
            "reasoning_config",
            "reasoning_config_json",
            {"enabled": True, "style": "thinking"},
            '{"enabled":true,"style":"thinking"}',
        ),
        ("extra_headers", "extra_headers_json", {"X-A": "1"}, '{"X-A": "1"}'),
    ]
    for field, column, value, stored in optional + clearable:
        before = columns()
        assert providers_db.update_provider("p", **{field: value})
        after = columns()
        assert after == {**before, column: stored, "updated_at": after["updated_at"]}
    for field, _column, _value, _stored in optional:
        before = columns()
        assert providers_db.update_provider("p", **{field: None}) is False
        assert columns() == before
    for field, column, _value, _stored in clearable:
        before = columns()
        assert before[column] is not None
        assert providers_db.update_provider("p", **{field: None})
        after = columns()
        assert after == {**before, column: None, "updated_at": after["updated_at"]}
    assert providers_db.update_provider("missing", display_name = "Q") is False
