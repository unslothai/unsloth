# SPDX-License-Identifier: AGPL-3.0-only

import asyncio
import sqlite3
from pathlib import Path

import pytest
from fastapi import HTTPException

from routes import inference
from storage import api_usage_db


def test_api_usage_history_rejects_invalid_days_and_api_key(monkeypatch):
    async def allow_owner():
        return None

    monkeypatch.setattr(inference.auth_policy, "require_owner", allow_owner)

    with pytest.raises(HTTPException) as error:
        asyncio.run(inference.api_usage_history(days = 30, _subject = "owner", via_api_key = True))
    assert error.value.status_code == 403

    with pytest.raises(HTTPException) as error:
        asyncio.run(inference.api_usage_history(days = 14, _subject = "owner", via_api_key = False))
    assert error.value.status_code == 422


def test_summarize_api_usage_aggregates_accounts_and_handles_nulls(monkeypatch, tmp_path):
    day_ms = 86_400_000
    today = 20_000
    now_ms = today * day_ms + 3600

    dbs = {}
    for name, rows in {
        "alice": [
            (today * day_ms + 10, "model-a", 120, "ok"),
            ((today - 2) * day_ms + 10, "model-b", None, "error"),
            ((today - 10) * day_ms + 10, "old-model", 999, "ok"),
        ],
        "bob": [
            (today * day_ms + 20, "model-a", 80, "ok"),
            (today * day_ms + 30, None, 50, "error"),
        ],
    }.items():
        path = tmp_path / f"{name}.db"
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE api_usage_events (created_at INTEGER, model TEXT, total_tokens INTEGER, status TEXT)"
        )
        conn.executemany("INSERT INTO api_usage_events VALUES (?, ?, ?, ?)", rows)
        conn.commit()
        conn.close()
        dbs[name] = path

    current = {"name": None}

    def fake_run_as(account, fn):
        current["name"] = account
        return fn()

    def fake_path():
        return dbs[current["name"]]

    def fake_conn(*, _manage_keeper = False):
        conn = sqlite3.connect(dbs[current["name"]])
        conn.row_factory = sqlite3.Row
        return conn

    import storage.studio_db as studio_db

    monkeypatch.setattr(api_usage_db, "run_as", fake_run_as)
    monkeypatch.setattr(studio_db, "studio_db_path", fake_path)
    monkeypatch.setattr(api_usage_db, "get_connection", fake_conn)

    result = api_usage_db.summarize_api_usage(7, now_ms, ["alice", "bob"])
    assert len(result["days"]) == 7
    assert result["days"][-1] == {"day": today, "requests": 3, "tokens": 250}
    assert result["days"][-3] == {"day": today - 2, "requests": 1, "tokens": 0}
    assert result["models"] == [
        {"model": "model-a", "requests": 2, "tokens": 200},
        {"model": "unknown", "requests": 1, "tokens": 50},
        {"model": "model-b", "requests": 1, "tokens": 0},
    ]
    assert result["other"] is None


def test_summarize_api_usage_rolls_models_past_twenty_into_other(monkeypatch, tmp_path):
    import storage.studio_db as studio_db

    path = tmp_path / "many.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE api_usage_events (created_at INTEGER, model TEXT, total_tokens INTEGER, status TEXT)"
    )
    day_ms = 86_400_000
    conn.executemany(
        "INSERT INTO api_usage_events VALUES (?, ?, ?, 'completed')",
        [(20_000 * day_ms, f"model-{index:02d}", 1000 - index) for index in range(30)],
    )
    conn.commit()
    conn.close()

    def connect(*, _manage_keeper = False):
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(api_usage_db, "run_as", lambda account, fn: fn())
    monkeypatch.setattr(studio_db, "studio_db_path", lambda: path)
    monkeypatch.setattr(api_usage_db, "get_connection", connect)

    result = api_usage_db.summarize_api_usage(7, 20_000 * day_ms + 1, ["owner"])
    assert [row["model"] for row in result["models"]] == [
        f"model-{index:02d}" for index in range(20)
    ]
    assert result["other"] == {"models": 10, "requests": 10, "tokens": sum(range(971, 981))}
    for key in ("requests", "tokens"):
        listed = sum(row[key] for row in result["models"]) + result["other"][key]
        assert listed == sum(day[key] for day in result["days"])
