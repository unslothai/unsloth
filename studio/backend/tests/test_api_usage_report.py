# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage as auth_storage
from auth.authentication import authenticated_without_credential, get_current_subject
from core.inference.api_monitor import ApiMonitor
from routes import api_usage as usage_route
from storage import api_usage_report, studio_db
from storage.api_usage_db import NO_API_KEY, ApiUsageReceipt, record_api_usage
from storage.api_usage_report import usage_csv, usage_report
from utils.account_context import OWNER, bind_account, reset_account
from dataclasses import replace

PARIS = ZoneInfo("Europe/Paris")
NOW = datetime(2026, 6, 15, 14, 30, tzinfo = PARIS)
KEYS = [
    {"id": 7, "name": "laptop", "key_prefix": "abcd1234", "is_active": 1},
    {"id": 8, "name": "=cmd()", "key_prefix": "ffff0000", "is_active": 0},
]


@pytest.fixture(autouse = True)
def usage_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(auth_storage, "list_api_keys", lambda *args, **kwargs: KEYS)


_count = iter(range(10_000))


def _use(
    when: datetime,
    prompt = 40,
    completion = 10,
    *,
    key = 7,
    cached = None,
    **extra,
) -> None:
    fields = {"subject": "me", "model": "unsloth/Qwen3-4B-GGUF", "endpoint": "/v1/chat/completions"}
    assert record_api_usage(
        ApiUsageReceipt(
            id = f"r{next(_count)}",
            status = "completed",
            prompt_tokens = prompt,
            completion_tokens = completion,
            total_tokens = prompt + completion,
            created_at = int(when.timestamp() * 1000),
            cached_tokens = cached,
            api_key_id = key,
            **{**fields, **extra},
        )
    )


def _report(range_name = "7d", **extra):
    return usage_report(
        range_name,
        subject = "me",
        tz_name = "Europe/Paris",
        now_ms = int(NOW.timestamp() * 1000),
        **extra,
    )


def test_days_follow_the_callers_timezone():
    _use(datetime(2026, 6, 14, 23, 50, tzinfo = PARIS))
    _use(datetime(2026, 6, 15, 0, 10, tzinfo = PARIS), 100, 1)
    series = _report()["series"]
    assert len(series) == 7
    assert [day["totalTokens"] for day in series[-2:]] == [50, 101]
    assert series[-1]["start"] == int(datetime(2026, 6, 15, tzinfo = PARIS).timestamp() * 1000)


def test_the_last_day_is_split_by_the_hour():
    _use(NOW - timedelta(minutes = 5))
    _use(NOW - timedelta(hours = 22))
    _use(NOW - timedelta(hours = 25), 999)
    report = _report("24h")
    assert report["resolution"] == "hour"
    assert len(report["series"]) == 24
    assert report["series"][-1]["totalTokens"] == 50
    assert report["totals"]["totalTokens"] == 100


def test_a_day_with_a_clock_change_stays_one_day():
    fall_back = datetime(2026, 10, 25, 23, 30, tzinfo = PARIS)
    _use(fall_back)
    _use(datetime(2026, 10, 25, 0, 30, tzinfo = PARIS))
    report = usage_report(
        "7d", subject = "me", tz_name = "Europe/Paris", now_ms = int(fall_back.timestamp() * 1000) + 1
    )
    assert report["series"][-1]["requests"] == 2


def test_breakdowns_name_models_keys_and_endpoints():
    _use(NOW, 500, 100, key = 7, cached = 300)
    _use(NOW, 10, 10, key = 8, model = "gemma", endpoint = "/v1/messages")
    _use(NOW, 1, 1, key = NO_API_KEY)
    _use(NOW, 2, 1, key = None)
    _use(NOW, 3, 1, key = 99)
    report = _report()
    assert [m["label"] for m in report["models"]] == ["Qwen3-4B-GGUF", "gemma"]
    assert [(k["label"], k["detail"]) for k in report["keys"]] == [
        ("laptop", "sk-unsloth-abcd1234…"),
        ("=cmd()", "sk-unsloth-ffff0000… · revoked"),
        ("Deleted key", None),
        ("Before keys were tracked", None),
        ("No API key", None),
    ]
    assert [e["label"] for e in report["endpoints"]] == ["/v1/chat/completions", "/v1/messages"]
    assert report["totals"]["cachedTokens"] == 300
    assert report["models"][1]["cachedTokens"] is None


def test_the_trend_compares_with_the_same_part_of_the_previous_period():
    _use(NOW, 100, 0)
    _use(NOW - timedelta(days = 7, hours = 1), 40, 0)
    _use(NOW - timedelta(days = 7) + timedelta(hours = 1), 900, 0)
    assert _report()["previousTotalTokens"] == 40


def test_only_the_callers_requests_count():
    _use(NOW, subject = "someone else")
    report = _report()
    assert report["totals"]["requests"] == 0
    assert report["models"] == report["keys"] == report["endpoints"] == []


def test_the_cache_share_leaves_out_requests_that_reported_none():
    _use(NOW, 1000, 10, cached = 800)
    _use(NOW, 9000, 10)
    totals = _report()["totals"]
    assert (totals["cachedTokens"], totals["cacheKnownInputTokens"]) == (800, 1000)


def test_cached_tokens_never_exceed_the_prompt():
    _use(NOW, 10, 5, cached = 50)
    assert _report()["totals"]["cachedTokens"] == 10


def test_the_csv_matches_the_report_and_cannot_run_formulas():
    _use(NOW, 500, 100, key = 8, cached = 300)
    _use(NOW, 500, 100, key = 8)
    _use(NOW - timedelta(days = 1), 1, 1, key = 7)
    text = usage_csv("7d", subject = "me", tz_name = "Europe/Paris", now_ms = int(NOW.timestamp() * 1000))
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [(r["period_start"], r["api_key"], r["requests"]) for r in rows] == [
        ("2026-06-14", "laptop", "1"),
        ("2026-06-15", "'=cmd()", "2"),
    ]
    assert rows[1]["cached_input_tokens"] == "300" and rows[0]["cached_input_tokens"] == ""


def test_a_database_from_before_the_columns_keeps_its_usage(tmp_path):
    with sqlite3.connect(tmp_path / "studio.db") as conn:
        conn.execute(
            "CREATE TABLE api_usage_events (id TEXT NOT NULL PRIMARY KEY, subject TEXT NOT NULL, "
            "endpoint TEXT NOT NULL, model TEXT NOT NULL, status TEXT NOT NULL, "
            "prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, "
            "total_tokens INTEGER NOT NULL, created_at INTEGER NOT NULL) WITHOUT ROWID"
        )
        conn.execute(
            "INSERT INTO api_usage_events VALUES ('old', 'me', '/v1/responses', 'm', 'completed', 3, 4, 7, ?)",
            (int(NOW.timestamp() * 1000),),
        )
    _use(NOW, key = 7)
    report = _report()
    assert report["totals"]["totalTokens"] == 57
    assert report["keys"][-1]["label"] == "Before keys were tracked"


@pytest.mark.parametrize(("key_id", "stored"), [(7, 7), (None, NO_API_KEY)])
def test_a_request_is_filed_under_the_key_that_sent_it(key_id, stored):
    receipts = []
    monitor = ApiMonitor(terminal_callback = receipts.append)
    token = bind_account(replace(OWNER, via_api_key = True, key_id = key_id))
    try:
        entry = monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = "m",
            prompt = "",
            subject = "me",
            via_api_key = True,
        )
    finally:
        reset_account(token)
    monitor.set_usage(entry, prompt_tokens = 10, included_cache_hits = 6, completion_tokens = 2)
    monitor.finish(entry)
    assert (receipts[0].api_key_id, receipts[0].cached_tokens) == (stored, 6)


def test_the_route_reports_for_the_signed_in_caller(monkeypatch):
    app = FastAPI()
    app.include_router(usage_route.router, prefix = "/api/usage")
    app.dependency_overrides[get_current_subject] = lambda: "me"
    keyless = [False]
    app.dependency_overrides[authenticated_without_credential] = lambda: keyless[0]
    client = TestClient(app)
    monkeypatch.setattr(api_usage_report.time, "time", lambda: NOW.timestamp())
    _use(NOW)
    body = client.get("/api/usage?range=7d&tz=Europe/Paris").json()
    assert body["totals"]["totalTokens"] == 50 and body["recording"] is True
    assert client.get("/api/usage?range=1y").status_code == 422
    exported = client.get("/api/usage/export?range=7d")
    assert exported.headers["content-type"].startswith("text/csv")
    assert "Qwen3-4B-GGUF" in exported.text
    keyless[0] = True
    for path in ("/api/usage", "/api/usage/export"):
        refused = client.get(path)
        assert refused.status_code == 403 and "laptop" not in refused.text


def test_usage_needs_a_sign_in():
    app = FastAPI()
    app.include_router(usage_route.router, prefix = "/api/usage")
    assert TestClient(app).get("/api/usage").status_code in (401, 403)
