# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import storage as auth_storage
from auth.authentication import authenticated_without_credential, get_current_subject
from core.inference import connection_api
from core.inference.api_monitor import ApiMonitor
from core.inference.model_prices import catalog_prices
from routes import providers as providers_route
from routes import usage as usage_route
from storage import providers_db, studio_db, usage_report as report_module
from storage.api_usage_db import APP, NO_API_KEY, ApiUsageReceipt, record_api_usage
from storage.profile_stats_db import archive_chat_usage
from storage.usage_report import save_model_price, usage_csv, usage_report
from utils.account_context import OWNER, bind_account, reset_account
from dataclasses import replace

PARIS = ZoneInfo("Europe/Paris")
NOW = datetime(2026, 6, 15, 14, 30, tzinfo = PARIS)
SOURCES = ("chats", "api", "unsloth")
KEYS = [
    {"id": 7, "name": "laptop", "key_prefix": "abcd1234", "is_active": 1},
    {"id": 8, "name": "=cmd()", "key_prefix": "ffff0000", "is_active": 0},
]


@pytest.fixture(autouse = True)
def usage_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(providers_db, "_schema_ready", set())
    monkeypatch.setattr(report_module, "_replies", {})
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


def _reply(
    when: datetime,
    usage: dict,
    details: dict | None = None,
    **extra,
) -> str:
    chat, stamp = f"c{next(_count)}", int(when.timestamp() * 1000)
    metadata = {"contextUsage": usage, "responseDetails": details, **extra}
    conn = studio_db.get_connection()
    try:
        conn.execute(
            "INSERT INTO chat_threads (id, title, model_type, model_id, created_at, updated_at) "
            "VALUES (?, 'T', 'base', 'm', ?, ?)",
            (chat, stamp, stamp),
        )
        conn.execute(
            "INSERT INTO chat_messages (id, thread_id, role, content_json, metadata_json, created_at) "
            "VALUES (?, ?, 'assistant', '[]', ?, ?)",
            (f"{chat}-a", chat, json.dumps(metadata), stamp),
        )
        conn.commit()
    finally:
        conn.close()
    return chat


def _claude(
    model = "claude-opus-5",
    provider = "p1",
    **details,
) -> dict:
    return {
        "modelId": f"external::{provider}::{model}",
        "responseModelId": model,
        "providerId": provider,
        "providerName": "Claude",
        "providerType": "anthropic",
        **details,
    }


def _spent(prompt, completion, **extra) -> dict:
    return {
        "promptTokens": prompt,
        "completionTokens": completion,
        "totalTokens": prompt + completion,
        **extra,
    }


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


def test_chats_api_requests_and_studios_own_calls_add_up():
    _reply(NOW, _spent(1000, 100, modelId = "unsloth/Qwen3-4B-GGUF"))
    _reply(NOW, _spent(2000, 200), _claude())
    _use(NOW, 300, 30)
    _use(NOW, 40, 4, key = None, via_api_key = False, origin = APP, provider_id = "p1", provider_model = "m")
    providers_db.create_provider("p1", "anthropic", "Work Claude", "https://api.anthropic.com/v1")
    report = _report()
    assert report["totals"]["totalTokens"] == 1100 + 2200 + 330 + 44
    assert [(p["id"], p["label"], p["totalTokens"]) for p in report["providers"]] == [
        ("p1", "Work Claude", 2244),
        ("local", "This computer", 1430),
    ]
    assert [m["totalTokens"] for m in report["models"]] == [2200, 1430, 44]
    assert sum(report["providers"][0]["tokenSeries"]) == 2244
    by_source = {source: _report(source = source)["totals"]["totalTokens"] for source in SOURCES}
    assert by_source == {"chats": 3300, "api": 330, "unsloth": 44}


def test_one_provider_can_be_picked_and_the_others_stay_listed():
    _reply(NOW, _spent(1000, 100, modelId = "local-model"))
    _reply(NOW, _spent(2000, 200), _claude())
    report = _report(provider = "p1")
    assert report["totals"]["totalTokens"] == 2200
    assert [m["provider"] for m in report["models"]] == ["p1"]
    assert len(report["providers"]) == 2


def _delete_chat(chat: str) -> None:
    conn = studio_db.get_connection()
    try:
        archive_chat_usage(conn, {chat})
        conn.execute("DELETE FROM chat_threads WHERE id = ?", (chat,))
        conn.execute("DELETE FROM chat_messages WHERE thread_id = ?", (chat,))
        conn.commit()
    finally:
        conn.close()


def test_a_deleted_chat_keeps_its_provider_model_and_cost():
    usage = _spent(2000, 200, cachedTokens = 500, cacheWriteTokens = 90, cacheWriteHourTokens = 60)
    details = _claude(responseModelId = "claude-opus-5-20260724")
    details["finishedAt"] = int(NOW.timestamp() * 1000) + 9000
    chat = _reply(NOW, {**usage, "speed": "fast"}, details)
    before = _report()
    _delete_chat(chat)
    assert _report() == before
    assert before["providers"][0]["label"] == "Claude"
    assert before["models"][0]["detail"] == "claude-opus-5"


def test_a_stopped_reply_is_filed_under_the_model_that_was_asked():
    stamp = {"modelId": "external::p1::claude-opus-5", "label": "claude-opus-5"}
    stamp |= {"providerType": "anthropic", "providerName": "Claude"}
    chat = _reply(NOW, None, modelStamp = stamp, timing = {"tokenCount": 30})
    _reply(
        NOW, None, modelStamp = {"modelId": "m", "providerType": "local"}, timing = {"tokenCount": 5}
    )
    before = _report()
    assert [(m["provider"], m["detail"], m["totalTokens"]) for m in before["models"]] == [
        ("p1", "claude-opus-5", 30),
        ("local", "m", 5),
    ]
    _delete_chat(chat)
    assert _report() == before


@pytest.mark.parametrize("named", [{"providerName": "Claude"}, {}], ids = ["named", "unnamed"])
def test_a_research_report_is_filed_under_the_provider_that_wrote_it(named):
    report = {**_spent(500, 50), "modelId": "claude-opus-5"}
    report |= {"providerId": "p1", "providerType": "anthropic"}
    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    chat = _reply(NOW, _spent(10, 1, modelId = "m"), researchUsage = {**report, **named})
    before = _report()
    assert [(m["provider"], m["detail"], m["totalTokens"]) for m in before["models"]] == [
        ("p1", "claude-opus-5", 550),
        ("local", "m", 11),
    ]
    _delete_chat(chat)
    assert _report() == before
    providers_db.delete_provider("p1")
    after = _report()
    assert after["totals"] == before["totals"] and after["totals"]["cost"]["total"] > 0
    label = named.get("providerName", "Removed provider")
    assert {p["id"]: p["label"] for p in after["providers"]}["p1"] == label


@pytest.mark.parametrize("asked_with", ["claude-opus-5", "m"], ids = ["same model", "another model"])
def test_a_research_reports_cache_writes_are_priced(asked_with):
    from core import research_runs as worker

    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    million = 1_000_000
    raw = {
        "prompt_tokens": million,
        "completion_tokens": 0,
        "total_tokens": million,
        "cache_creation_input_tokens": million,
        "cache_creation": {"ephemeral_1h_input_tokens": 400_000},
    }
    request = {"providerId": "p1", "providerType": "anthropic", "externalModel": "claude-opus-5"}
    run = {"config": {"inferenceRequest": request}}
    report = worker._report_usage(run, worker._normalize_completion_usage(raw))
    details = _claude() if asked_with != "m" else None
    chat = _reply(NOW, _spent(0, 0, modelId = asked_with), details, researchUsage = report)
    before = _report()
    assert before["totals"]["cost"]["total"] == 0.6 * 6.25 + 0.4 * 10
    _delete_chat(chat)
    assert _report() == before


def test_a_reply_and_its_research_report_are_priced_by_themselves():
    providers_db.create_provider("p1", "openai", "OpenAI", "https://api.openai.com/v1")
    details = _claude("gpt-5.5", providerType = "openai")
    report = {**_spent(300_000, 0), "modelId": "gpt-5.5", "providerId": "p1"}
    report["providerType"] = "openai"
    chat = _reply(NOW, _spent(100_000, 0), details, researchUsage = report)
    before = _report()
    assert before["totals"]["cost"]["total"] == 0.1 * 5 + 0.3 * 10
    assert [m["detail"] for m in before["models"]] == ["gpt-5.5"]
    _delete_chat(chat)
    assert _report() == before


def test_a_reply_gains_its_tokens_after_it_was_first_saved():
    chat = _reply(NOW, None)
    assert _report()["totals"]["requests"] == 0
    conn = studio_db.get_connection()
    try:
        usage = json.dumps({"contextUsage": _spent(10, 1)})
        conn.execute(
            "UPDATE chat_messages SET metadata_json = ? WHERE thread_id = ?", (usage, chat)
        )
        conn.commit()
    finally:
        conn.close()
    assert _report()["totals"]["totalTokens"] == 11


def test_an_api_request_is_filed_under_the_connection_it_used():
    providers_db.create_provider(
        "p1", "openai", "OpenAI", "https://api.openai.com/v1", models = ["gpt-5.5"]
    )
    (published,) = connection_api.available_models()
    _use(NOW, model = published)
    _use(NOW, model = "external::p1::gpt-5.5", cached = 0)
    _use(NOW, model = "connection::old-model-0123456789abcdef01234567")
    models = _report()["models"]
    assert [(m["provider"], m["detail"], m["requests"]) for m in models] == [
        ("p1", "gpt-5.5", 2),
        ("removed", "old-model", 1),
    ]


def test_a_deleted_connection_keeps_its_name_and_cost():
    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    _use(NOW, 1_000_000, 0, provider_id = "p1", provider_model = "claude-opus-5")
    _reply(NOW, _spent(1_000_000, 0), _claude())
    before = _report()
    assert before["totals"]["cost"]["total"] == 10
    assert providers_db.delete_provider("p1")
    assert _report() == before
    assert [p["label"] for p in _report(source = "api")["providers"]] == ["Claude"]


@pytest.mark.parametrize("change", [{"is_enabled": False}, {"base_url": "https://b.test/v1"}])
def test_an_edited_connection_keeps_the_exact_model_name(change):
    providers_db.create_provider(
        "p1", "custom", "Box", "https://a.test/v1", models = ["org/model:free"]
    )
    (published,) = connection_api.available_models()
    _use(NOW, model = published, provider_id = "p1", provider_model = "org/model:free")
    before = _report()
    providers_db.update_provider("p1", **change)
    assert _report() == before
    assert [(m["provider"], m["detail"]) for m in before["models"]] == [("p1", "org/model:free")]


def test_a_dated_reply_joins_the_model_that_was_picked():
    details = _claude(responseModelId = "claude-opus-5-20260724")
    _reply(NOW, _spent(10, 1), details)
    _reply(NOW, _spent(10, 1), _claude())
    assert [m["detail"] for m in _report()["models"]] == ["claude-opus-5"]


def test_cost_uses_the_price_list_and_splits_by_kind():
    million = 1_000_000
    usage = _spent(million, 100_000, cachedTokens = 600_000, cacheWriteTokens = 100_000)
    _reply(NOW, usage, _claude())
    totals = _report()["totals"]
    assert totals["cost"] == {
        "total": 4.925,
        "input": 1.5,
        "cacheRead": 0.3,
        "cacheWrite": 0.625,
        "output": 2.5,
        "cacheSavings": 2.7,
        "unsplit": 0,
        "charged": 0,
    }
    assert totals["pricedTokens"] == totals["totalTokens"]


def test_long_kept_cache_writes_and_fast_mode_cost_more():
    million = 1_000_000
    _reply(
        NOW,
        _spent(million, 0, cacheWriteTokens = million, cacheWriteHourTokens = 400_000, speed = "fast"),
        _claude(),
    )
    assert _report()["totals"]["cost"]["cacheWrite"] == 7.5 + 8


def test_an_api_requests_cache_writes_are_priced():
    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    _use(NOW, 1_000_000, 0, model = "external::p1::claude-opus-5", cache_write_tokens = 1_000_000)
    assert _report()["totals"]["cost"]["total"] == 6.25


def _looped(*turns: dict) -> dict:
    from core.inference import studio_tool_loop as loop

    totals: dict = {}
    for usage in turns:
        turn: dict = {}
        loop._update_usage_snapshot(turn, usage)
        loop._merge_usage(totals, turn)
        totals["context_tokens"] = loop._pass_context_tokens(turn)
    return totals


def _turn(
    prompt,
    output = 0,
    **extra,
) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": output, **extra}


@pytest.mark.parametrize(
    ("turns", "cost"),
    [([_turn(50_000)] * 6, 1.5), ([_turn(300_000)] * 2, 6.0), ([_turn(270_000, 4_000)], 1.47)],
    ids = ["many short", "long", "output is not input"],
)
def test_a_tool_loop_is_long_only_when_one_of_its_prompts_is(turns, cost):
    from routes import inference

    providers_db.create_provider("p1", "openai", "OpenAI", "https://api.openai.com/v1")
    usage, receipts = _looped(*turns), []
    monitor = ApiMonitor(terminal_callback = receipts.append)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inference, "api_monitor", monitor)
        entry = monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = "gpt-5.5",
            prompt = "",
            subject = "me",
            via_api_key = True,
            provider_id = "p1",
            provider_model = "gpt-5.5",
        )
        inference._monitor_usage(entry, usage)
        monitor.finish(entry)
    assert record_api_usage(replace(receipts[0], created_at = int(NOW.timestamp() * 1000)))
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    saved = _spent(prompt, output, contextTokens = usage["context_tokens"])
    if "largest_prompt_tokens" in usage:
        saved["largestPromptTokens"] = usage["largest_prompt_tokens"]
    _reply(NOW, saved, _claude("gpt-5.5", providerType = "openai"))
    for source in ("api", "chats"):
        assert _report(source = source)["totals"]["cost"]["total"] == pytest.approx(cost)


def test_a_tool_loop_keeps_fast_mode():
    assert _looped(_turn(5, speed = "fast"), _turn(6, speed = "fast"))["speed"] == "fast"
    assert "speed" not in _looped(_turn(5, speed = "standard"))


def test_an_api_request_keeps_its_billing_modifiers():
    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    receipts, million = [], 1_000_000
    monitor = ApiMonitor(terminal_callback = receipts.append)
    entry = monitor.start(
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "external::p1::claude-opus-5",
        prompt = "",
        subject = "me",
        via_api_key = True,
        provider_id = "p1",
        provider_model = "claude-opus-5",
    )
    monitor.set_usage(
        entry,
        prompt_tokens = million,
        included_cache_writes = million,
        included_hour_cache_writes = million,
        fast = True,
        completion_tokens = 0,
    )
    monitor.finish(entry)
    assert record_api_usage(replace(receipts[0], created_at = int(NOW.timestamp() * 1000)))
    assert _report()["totals"]["cost"]["total"] == 20
    _use(NOW, million, 0, model = "external::p1::claude-opus-5", cache_write_tokens = million)
    assert _report()["totals"]["cost"]["total"] == 26.25


def test_a_connections_embedder_is_named_without_the_connection():
    providers_db.create_provider("p1", "custom", "Box/one", "http://box.local/v1")
    embedder = {"model": "connection:box/one/BAAI/bge-m3", "provider_model": "BAAI/bge-m3"}
    _use(NOW, **embedder, provider_id = "p1")
    _use(NOW, 1, 1, model = "connection:gone/bge-m3", provider_model = "bge-m3", provider_id = "p2")
    assert [(m["provider"], m["detail"]) for m in _report()["models"]] == [
        ("p1", "BAAI/bge-m3"),
        ("removed", "bge-m3"),
    ]


@pytest.mark.parametrize(
    ("kind", "model", "context", "cost"),
    [
        ("openai", "gpt-5.5", 1_000, 5.0),
        ("openai", "gpt-5.5", 300_000, 10.0),
        ("openai_codex", "gpt-5.5-2026-04-23", 1_000, 5.0),
        ("anthropic", "claude-opus-5-6", 1_000, None),
        ("ollama", "gpt-5.5", 1_000, None),
        ("local", "gpt-5.5", 1_000, None),
    ],
)
def test_only_models_with_a_known_price_have_a_cost(kind, model, context, cost):
    usage = _spent(1_000_000, 0, contextTokens = context)
    _reply(NOW, usage, _claude(model, providerType = kind))
    found = _report()["totals"]["cost"]
    assert (found and found["total"]) == cost


def _tier(over, usd, output, **extra) -> dict:
    return {"input": usd, "output": output, **extra, "tier": {"type": "context", "size": over}}


CATALOG = catalog_prices(
    {
        "anthropic": {
            "models": {
                "claude-opus-5": {"cost": {"input": 6, "output": 30, "cache_read": 0.6}},
                "claude-opus-5-5": {
                    "cost": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}
                },
                "claude-haiku-5-5": {
                    "cost": {"input": 0.1, "output": 0.5, "tiers": [_tier(100_000, 0.5, 2.5)]}
                },
            }
        },
        "google": {
            "models": {
                "gemini-3.1-pro-preview": {
                    "cost": {"input": 2, "output": 12, "tiers": [_tier(200_000, 4, 18)]}
                }
            }
        },
        "openrouter": {
            "models": {
                "Qwen/Qwen4-Max": {"cost": {"input": 1, "output": 4}},
                "google/gemma-4-31b-it:free": {"cost": {"input": 0, "output": 0}},
                "openrouter/auto": {"cost": {"input": -1, "output": -1}},
                "broken/text": {"cost": {"input": "1", "output": True}},
                "broken/none": {"cost": None},
            }
        },
        "ollama-cloud": {"models": {"gpt-oss:20b": {"cost": {"input": 1, "output": 1}}}},
    }
)


@pytest.mark.parametrize(
    ("kind", "model", "largest", "cost"),
    [
        ("anthropic", "claude-opus-5-5", 1_000, 4.0),
        ("claude_agent", "claude-opus-5-5-20260922", 1_000, 4.0),
        ("anthropic", "claude-opus-5", 1_000, 6.0),
        ("anthropic", "claude-opus-4-8", 1_000, 5.0),
        ("anthropic", "claude-opus-5-9", 1_000, None),
        ("anthropic", "claude-haiku-5-5", 100_000, 0.1),
        ("anthropic", "claude-haiku-5-5", 100_001, 0.5),
        ("gemini", "gemini-3.1-pro-preview", 150_000, 2.0),
        ("gemini", "gemini-3.1-pro-preview", 250_000, 4.0),
        ("openrouter", "qwen/qwen4-max", 1_000, 1.0),
        ("openrouter", "qwen/qwen4-max:nitro", 1_000, None),
        ("openrouter", "google/gemma-4-31b-it:free", 1_000, 0.0),
        ("openrouter", "openrouter/auto", 1_000, None),
        ("openrouter", "broken/text", 1_000, None),
        ("openrouter", "broken/none", 1_000, None),
        ("ollama", "gpt-oss:20b", 1_000, None),
        ("custom", "claude-opus-5-5", 1_000, None),
    ],
)
def test_the_daily_catalog_prices_a_model_before_the_built_in_list(kind, model, largest, cost):
    providers_db.create_provider("p1", kind, "P", "https://p.test/v1")
    million = 1_000_000
    _reply(NOW, _spent(million, 0, largestPromptTokens = largest), _claude(model, providerType = kind))
    _use(NOW, million, 0, provider_id = "p1", provider_model = model, largest_prompt_tokens = largest)
    for source in ("chats", "api"):
        found = _report(source = source, catalog = CATALOG)["totals"]["cost"]
        assert (found and found["total"]) == cost, source


def test_requests_on_both_sides_of_a_price_step_are_priced_apart():
    providers_db.create_provider("p1", "anthropic", "Claude", "https://api.anthropic.com/v1")
    for prompt in (50_000, 100_000, 150_000, 300_000):
        _use(NOW, prompt, 0, provider_id = "p1", provider_model = "claude-haiku-5-5")
    total = _report(source = "api", catalog = CATALOG)["totals"]["cost"]["total"]
    assert total == pytest.approx(0.15 * 0.1 + 0.45 * 0.5)


def test_catalog_cache_prices_and_fast_mode():
    million = 1_000_000
    usage = _spent(3 * million, 0, cachedTokens = million, cacheWriteTokens = 2 * million)
    _reply(
        NOW,
        {**usage, "cacheWriteHourTokens": million, "speed": "fast"},
        _claude("claude-opus-5-5"),
    )
    cost = _report(catalog = CATALOG)["totals"]["cost"]
    assert (cost["cacheRead"], cost["cacheWrite"]) == (0.4, 2 * (5 + 8))
    assert cost["cacheSavings"] == 7.6


def test_your_own_price_wins_and_can_be_taken_back():
    million = 1_000_000
    usage = _spent(million, million, cachedTokens = 500_000, contextTokens = 300_000, speed = "fast")
    _reply(NOW, usage, _claude("claude-opus-5-5"))
    _reply(NOW, _spent(million, 0), _claude("house-model", "p2", providerType = "custom"))

    def models() -> dict:
        found = _report(catalog = CATALOG)["models"]
        return {m["id"]: (m["cost"] and m["cost"]["total"], m["price"]) for m in found}

    before = models()
    assert before["p2::house-model"] == (None, None)
    assert before["p1::claude-opus-5-5"][1] == {
        "input": 4,
        "cachedInput": 0.2,
        "output": 20,
        "source": "catalog",
    }
    save_model_price("p1::claude-opus-5-5", {"input": 1, "output": 2, "cache_read": 0.5})
    save_model_price("p2::house-model", {"input": 0, "output": 0})
    after = models()
    assert after["p1::claude-opus-5-5"][0] == 2 * (0.5 + 0.25 + 2)
    assert after["p1::claude-opus-5-5"][1]["source"] == "custom"
    assert after["p2::house-model"][0] == 0
    exported = usage_csv("7d", subject = "me", now_ms = int(NOW.timestamp() * 1000), catalog = CATALOG)
    rows = {row["model"]: row for row in csv.DictReader(io.StringIO(exported))}
    assert rows["claude-opus-5-5"]["estimated_cost_usd"] == "5.500000"
    for model in after:
        save_model_price(model, None)
    assert models() == before


def _saved(usage: dict) -> dict:
    details = usage.get("prompt_tokens_details") or {}
    saved = _spent(
        usage["prompt_tokens"],
        usage["completion_tokens"],
        cachedTokens = details.get("cached_tokens", 0),
        largestPromptTokens = usage.get("largest_prompt_tokens"),
        costNanoUsd = usage.get("cost_nano_usd"),
        calls = usage.get("calls"),
    )
    return {key: value for key, value in saved.items() if value is not None}


def _record(
    usage: dict,
    model: str,
    kind = "anthropic",
) -> None:
    from routes import inference

    if not providers_db.get_provider("p1"):
        providers_db.create_provider("p1", kind, "P", "https://p.test/v1")
    receipts = []
    monitor = ApiMonitor(terminal_callback = receipts.append)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inference, "api_monitor", monitor)
        entry = monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = model,
            prompt = "",
            subject = "me",
            via_api_key = True,
            provider_id = "p1",
            provider_model = model,
        )
        inference._monitor_usage(entry, usage)
        monitor.finish(entry)
    at = int(NOW.timestamp() * 1000)
    assert record_api_usage(replace(receipts[0], id = f"r{next(_count)}", created_at = at))


def _both(
    usage: dict,
    model: str,
    kind = "anthropic",
    *,
    times = 1,
) -> list[dict]:
    for _ in range(times):
        _record(usage, model, kind)
        _reply(NOW, _saved(usage), _claude(model, providerType = kind))
    return [_report(source = s, catalog = CATALOG)["totals"] for s in ("api", "chats")]


def test_each_call_of_a_tool_loop_is_priced_by_its_own_prompt():
    prompts = (60_000, 70_000, 80_000, 90_000, 101_000)
    usage = _looped(*(_turn(prompt) for prompt in prompts))
    for totals in _both(usage, "claude-haiku-5-5", times = 2):
        assert totals["cost"]["total"] == pytest.approx(2 * (0.3 * 0.1 + 0.101 * 0.5))
        assert totals["pricedTokens"] == totals["totalTokens"] == 2 * sum(prompts)


@pytest.mark.parametrize("own", [None, {"input": 9, "output": 9}], ids = ["listed", "your price"])
def test_what_the_provider_charged_beats_every_price(own):
    if own:
        save_model_price("p1::qwen/qwen4-max", own)
    usage = _turn(1_000_000, 1_000_000, cost_nano_usd = 2_500_000_000)
    for totals in _both(usage, "qwen/qwen4-max", "openrouter"):
        cost = totals["cost"]
        assert (cost["total"], cost["charged"], cost["unsplit"]) == (2.5, 2.5, 0)
        assert cost["input"] + cost["output"] == pytest.approx(2.5)


def test_a_charge_without_a_known_price_is_not_split():
    for totals in _both(_turn(1_000, 10, cost_nano_usd = 70_000_000), "new/model", "openrouter"):
        assert (totals["cost"]["total"], totals["cost"]["unsplit"]) == (0.07, 0.07)
        assert totals["pricedTokens"] == 1_010


def test_a_call_that_lost_its_charge_is_estimated_beside_the_others():
    turns = (_turn(1_000_000, cost_nano_usd = 300_000_000), _turn(2_000_000))
    for totals in _both(_looped(*turns), "qwen/qwen4-max", "openrouter"):
        assert (totals["cost"]["total"], totals["cost"]["charged"]) == (2.3, 0.3)
    providers_db.delete_provider("p1")
    unlisted = _both(_looped(*turns), "new/model", "openrouter")
    assert [t["totalTokens"] - t["pricedTokens"] for t in unlisted] == [2_000_000] * 2


def test_a_deleted_chat_keeps_its_charge_and_its_calls():
    looped = _looped(_turn(60_000), _turn(101_000, cost_nano_usd = 5_000_000))
    chat = _reply(NOW, _saved(looped), _claude("claude-haiku-5-5"))
    before = _report(catalog = CATALOG)
    assert before["totals"]["cost"]["total"] == pytest.approx(0.06 * 0.1 + 0.005)
    _delete_chat(chat)
    assert _report(catalog = CATALOG) == before


@pytest.mark.parametrize("calls", ["x", [["a"]], [[1, 2]], [[5, 0, 0, 0, 0]], [[-1, 0, 0, 0, 1]]])
def test_a_damaged_call_list_falls_back_to_the_whole_reply(calls):
    _reply(NOW, _spent(1_000_000, 0, calls = calls), _claude("claude-opus-5-5"))
    assert _report(catalog = CATALOG)["totals"]["cost"]["total"] == 4


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-opus-5-5", "claude-opus-4-8"])
def test_saving_a_listed_price_unchanged_changes_nothing(model):
    usage = _spent(300_000, 9_000, cachedTokens = 50_000, cacheWriteTokens = 90_000, speed = "fast")
    _reply(NOW, {**usage, "cacheWriteHourTokens": 40_000}, _claude(model))
    before = _report(catalog = CATALOG)["models"][0]
    price = before["price"]
    same = {"input": price["input"], "output": price["output"], "cache_read": price["cachedInput"]}
    save_model_price(before["id"], same)
    after = _report(catalog = CATALOG)["models"][0]
    assert after["cost"] == before["cost"] and after["price"]["source"] == "custom"
    save_model_price(before["id"], {key: usd / 2 for key, usd in same.items()})
    halved = _report(catalog = CATALOG)["models"][0]["cost"]["total"]
    assert halved == pytest.approx(before["cost"]["total"] / 2, abs = 2e-6)


@pytest.mark.parametrize(
    ("when", "cost"),
    [
        (datetime(2026, 6, 15, 8, 30, tzinfo = ZoneInfo("UTC")), 2.0),
        (datetime(2026, 6, 15, 10, 0, tzinfo = ZoneInfo("UTC")), 1.0),
        (datetime(2026, 6, 14, 8, 30, tzinfo = ZoneInfo("UTC")), 1.0),
    ],
    ids = ["weekday peak", "weekday after peak", "Sunday"],
)
def test_deepseek_costs_double_at_its_peak_hours(when, cost):
    catalog = catalog_prices(
        {"deepseek": {"models": {"deepseek-v4-pro": {"cost": {"input": 1, "output": 2}}}}}
    )
    providers_db.create_provider("p1", "deepseek", "DeepSeek", "https://api.deepseek.com")
    _reply(when, _spent(1_000_000, 0), _claude("deepseek-v4-pro", providerType = "deepseek"))
    _use(when, 1_000_000, 0, provider_id = "p1", provider_model = "deepseek-v4-pro")
    for source in ("chats", "api"):
        assert _report(source = source, catalog = catalog)["totals"]["cost"]["total"] == cost


@pytest.mark.parametrize(
    ("event", "counted"),
    [
        ({"tool_name": "deep_research", "result": "Deep Research has started on that."}, True),
        ({"tool_name": "deep_research", "result": "Denied"}, False),
        ({"tool_name": "python", "result": "Deep Research has started"}, False),
    ],
    ids = ["started", "denied", "another tool"],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_a_turn_handed_to_research_is_counted_by_the_server(event, counted, wrapped, monkeypatch):
    from routes import inference

    receipts: list = []
    monitor = ApiMonitor(terminal_callback = receipts.append)
    monkeypatch.setattr(inference, "api_monitor", monitor)
    entry = monitor.start(
        endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "", subject = "me"
    )
    event = {"type": "tool_end", **event}
    usage = _looped(_turn(5, 1, cost_nano_usd = 3), _turn(6, 1, cost_nano_usd = 4))
    for chunk in ({"_toolEvent": event} if wrapped else event, {"choices": [], "usage": usage}):
        inference._monitor_openai_sse_line(entry, "data: " + json.dumps(chunk))
    inference._monitor_openai_sse_line(entry, "data: [DONE]")
    assert [(r.prompt_tokens, r.origin, r.cost_nano_usd) for r in receipts] == (
        [(11, APP, 7)] if counted else []
    )


def test_calls_that_were_all_charged_need_no_list():
    looped = _looped(*[_turn(9, cost_nano_usd = 2)] * 3)
    assert looped["cost_nano_usd"] == 6 and "calls" not in looped
    looped = _looped(*[_turn(9, cost_nano_usd = 2)] * 2, _turn(9))
    assert [len(call) for call in looped["calls"]] == [6, 5] and "cost_nano_usd" not in looped


def test_a_servers_own_calls_field_does_not_break_a_tool_loop():
    looped = _looped(_turn(5, calls = 1), _turn(6, calls = 2))
    assert looped["prompt_tokens"] == 11 and len(looped["calls"]) == 2
    inner = [[1, 0, 0, 0, 0], [4, 0, 0, 0, 0]]
    assert len(_looped(_turn(5, calls = inner), _turn(6))["calls"]) == 3


@pytest.mark.parametrize("path", ["monitored", "app"])
def test_claude_agent_usage_is_filed_under_the_model_that_answered(path, monkeypatch):
    import asyncio

    from routes import inference
    from storage import api_usage_db

    providers_db.create_provider("p1", "claude_agent", "Claude Agent", "")
    lines = [
        "data: " + json.dumps(chunk)
        for chunk in (
            {"model": "claude-opus-5-5", "choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": _turn(1_000_000)},
        )
    ]
    receipts: list = []
    if path == "app":
        monkeypatch.setattr(api_usage_db, "enqueue_api_usage", receipts.append)

        async def read():
            async def source():
                for line in lines:
                    yield line

            counted = api_usage_db.count_app_lines(source(), "title", "opus", "p1")
            return [line async for line in counted]

        assert asyncio.run(read()) == lines
    else:
        monitor = ApiMonitor(terminal_callback = receipts.append)
        monkeypatch.setattr(inference, "api_monitor", monitor)
        entry = monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = "opus",
            prompt = "",
            subject = "me",
            via_api_key = True,
            provider_id = "p1",
            provider_model = "opus",
        )
        for line in [*lines, "data: [DONE]"]:
            inference._monitor_openai_sse_line(entry, line)
    subject = {} if path == "monitored" else {"subject": "me"}
    at = int(NOW.timestamp() * 1000)
    assert record_api_usage(replace(receipts[0], created_at = at, **subject))
    (model,) = _report(catalog = CATALOG)["models"]
    assert (model["detail"], model["cost"]["total"]) == ("claude-opus-5-5", 4)


def test_research_and_app_calls_keep_their_charge():
    from core import research_runs as worker
    from storage.api_usage_db import app_receipt

    raw = {**_turn(10, 5), "total_tokens": 15, "cost_nano_usd": 7}
    usage = worker._normalize_completion_usage(raw)
    run = {"config": {"inferenceRequest": {"providerId": "p1", "externalModel": "m"}}}
    assert worker._report_usage(run, usage)["costNanoUsd"] == 7
    assert app_receipt("title", "m", raw, "p1").cost_nano_usd == 7


def test_cache_share_ignores_requests_from_before_it_was_recorded():
    for _ in range(90):
        _use(NOW, 1000, 0)
    for _ in range(10):
        _use(NOW, 1000, 0, cached = 800)
    totals = _report()["totals"]
    assert totals["cachedTokens"] / totals["cacheKnownInputTokens"] == 0.8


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
    monkeypatch.setattr(report_module.time, "time", lambda: NOW.timestamp())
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


def test_the_route_saves_a_price_for_the_signed_in_caller(monkeypatch):
    app = FastAPI()
    app.include_router(usage_route.router, prefix = "/api/usage")
    app.dependency_overrides[get_current_subject] = lambda: "me"
    keyless = [False]
    app.dependency_overrides[authenticated_without_credential] = lambda: keyless[0]
    client = TestClient(app)
    monkeypatch.setattr(report_module.time, "time", lambda: NOW.timestamp())
    monkeypatch.setattr(
        providers_route,
        "_model_catalog_cache",
        {"fetched_at": 1_000.5, "providers": {}, "prices": CATALOG},
    )
    _reply(NOW, _spent(1_000_000, 0), _claude("claude-opus-5-5"))

    def total() -> float:
        return client.get("/api/usage?range=7d").json()["totals"]["cost"]["total"]

    assert client.get("/api/usage").json()["pricesUpdatedAt"] == 1_000_500
    assert total() == 4
    body = {"model": "p1::claude-opus-5-5", "price": {"input": 3, "output": 9}}
    assert client.put("/api/usage/price", json = body).status_code == 204
    assert total() == 3
    for bad in ({"input": -1, "output": 1}, {"input": 1}, {"input": "x", "output": 1}):
        assert client.put("/api/usage/price", json = {**body, "price": bad}).status_code == 422
    assert client.put("/api/usage/price", json = {**body, "price": None}).status_code == 204
    assert total() == 4
    keyless[0] = True
    assert client.put("/api/usage/price", json = body).status_code == 403


def test_usage_needs_a_sign_in():
    app = FastAPI()
    app.include_router(usage_route.router, prefix = "/api/usage")
    assert TestClient(app).get("/api/usage").status_code in (401, 403)


def test_local_tool_prompts_count_in_chats_after_archiving():
    chat = _reply(
        NOW,
        _spent(140, 40, contextTokens = 150, cachedTokens = 20, priorToolInput = 100, priorToolCache = 50),
        {"modelId": "local-model"},
    )
    before = _report(source = "chats")["totals"]
    assert before["inputTokens"] == 240
    assert before["outputTokens"] == 40
    assert before["totalTokens"] == 280
    assert before["cachedTokens"] == 70
    _delete_chat(chat)
    assert _report(source = "chats")["totals"] == before
