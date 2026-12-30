# SPDX-License-Identifier: AGPL-3.0-only

import asyncio
import secrets
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth import storage as auth_storage
from auth.authentication import get_current_subject
from core.inference.api_monitor import ApiMonitor
from core.inference.llama_keepwarm import LlamaKeepWarmMiddleware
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
    assert result["days"][-1] == {"day": today, "requests": 3, "tokens": 250, "errors": 1}
    assert result["days"][-3] == {"day": today - 2, "requests": 1, "tokens": 0, "errors": 1}
    assert result["models"] == [
        {"model": "model-a", "requests": 2, "tokens": 200, "errors": 0},
        {"model": "unknown", "requests": 1, "tokens": 50, "errors": 1},
        {"model": "model-b", "requests": 1, "tokens": 0, "errors": 1},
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
    assert result["other"] == {
        "models": 10,
        "requests": 10,
        "tokens": sum(range(971, 981)),
        "errors": 0,
    }
    for key in ("requests", "tokens", "errors"):
        listed = sum(row[key] for row in result["models"]) + result["other"][key]
        assert listed == sum(day[key] for day in result["days"])


def _failing_app(monitor):
    app = FastAPI()
    app.add_middleware(LlamaKeepWarmMiddleware)

    @app.post("/v1/chat/completions")
    async def chat(payload: dict, subject: str = Depends(get_current_subject)):
        case = payload.get("case")
        if case == "refused":
            raise HTTPException(status_code = 400, detail = "No model loaded.")
        if case == "crash":
            raise RuntimeError("boom")
        if case in ("monitored", "stream-error"):
            entry = monitor.start(
                endpoint = "/v1/chat/completions",
                method = "POST",
                model = payload["model"],
                prompt = "",
                subject = subject,
                via_api_key = True,
            )
            monitor.fail(entry, "Too long for the context.")
            if case == "monitored":
                raise HTTPException(status_code = 400, detail = "Too long for the context.")
        return {"ok": True}

    @app.post("/v1/messages/count_tokens")
    async def count(payload: dict, subject: str = Depends(get_current_subject)):
        raise HTTPException(status_code = 400, detail = "Bad input.")

    return app


def test_every_failed_api_key_request_is_counted_once(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    monkeypatch.setattr(
        auth_storage, "_BOOTSTRAP_PW_PATH", tmp_path / "auth" / ".bootstrap_password"
    )
    owner = auth_storage.DEFAULT_ADMIN_USERNAME
    auth_storage.create_initial_user(
        username = owner, password = "human-password-123", jwt_secret = secrets.token_urlsafe(64)
    )
    key, _ = auth_storage.create_api_key(owner, "client")
    internal, _ = auth_storage.create_api_key(owner, "studio", internal = True)
    monitor = ApiMonitor(terminal_callback = api_usage_db.enqueue_api_usage)
    lease = api_usage_db.acquire_api_usage_writer()
    try:
        client = TestClient(_failing_app(monitor), raise_server_exceptions = False)

        def post(
            case,
            token = key,
            path = "/v1/chat/completions",
        ):
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            body = {"case": case, "model": f"model-{case}"}
            return client.post(path, headers = headers, json = body).status_code

        # Counted: refused before the monitor, refused after it, an error mid-stream, a crash.
        assert post("refused") == 400
        assert post("monitored") == 400
        assert post("stream-error") == 200
        assert post("crash") == 500
        # Not counted: no tokens and no error, no accepted key, an internal key, a token count.
        assert post("ok") == 200
        assert post("refused", token = "sk-unsloth-wrong") == 401
        assert post("refused", token = None) == 401
        assert post("refused", token = internal) == 400
        assert post("refused", path = "/v1/messages/count_tokens") == 400
    finally:
        api_usage_db.release_api_usage_writer(lease)

    accounts = [
        api_usage_db.AccountContext(row["account_id"], row["username"], row["role"])
        for row in auth_storage.list_accounts()
    ]
    result = api_usage_db.summarize_api_usage(7, int(time.time() * 1000), accounts)
    assert {row["model"]: (row["requests"], row["errors"]) for row in result["models"]} == {
        "model-refused": (1, 1),
        "model-monitored": (1, 1),
        "model-stream-error": (1, 1),
        "model-crash": (1, 1),
    }
    assert result["days"][-1] == {
        "day": result["days"][-1]["day"],
        "requests": 4,
        "tokens": 0,
        "errors": 4,
    }
