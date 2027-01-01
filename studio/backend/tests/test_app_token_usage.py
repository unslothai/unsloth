# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import csv
import io
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from auth import storage as auth_storage
from core.inference import api_monitor as monitor_module
from core.inference.api_monitor import ApiMonitor, saved_when_done, unsaved_reply
from storage import api_usage_db, studio_db
from storage.api_usage_db import APP, count_app_lines, note_app_usage, record_api_usage
from storage.usage_report import usage_report
from storage.profile_stats_db import compute_profile_stats, export_usage_csv
from utils.account_context import OWNER, bind_account, reset_account

UI = replace(OWNER, credential_gen = "g")
INTERNAL = replace(OWNER, credential_gen = "g", via_api_key = True, key_id = 9)


@pytest.fixture(autouse = True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(auth_storage, "list_api_keys", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        auth_storage, "get_account_by_id", lambda _id: SimpleNamespace(username = "me")
    )
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", record_api_usage)


def _request(
    account = UI,
    *,
    unsaved = False,
    scheduled = False,
    via_api_key = False,
    status = "completed",
    work = None,
):
    monitor = ApiMonitor(terminal_callback = record_api_usage)
    marked, bound = unsaved_reply.set(unsaved), bind_account(account)
    planned = saved_when_done.set(scheduled)
    try:
        entry = monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = "m",
            prompt = "x" * 40,
            subject = "me",
            via_api_key = via_api_key,
        )
        if work is None:
            monitor.set_usage(entry, prompt_tokens = 30, completion_tokens = 12)
        else:
            work(monitor, entry)
        monitor.finish(entry, status)
    finally:
        reset_account(bound)
        unsaved_reply.reset(marked)
        saved_when_done.reset(planned)


def _profile():
    return compute_profile_stats(days = 1, tz_name = "UTC", subject = "me")


def _api_page():
    return usage_report("24h", subject = "me", source = "api", tz_name = "UTC")["totals"]


def test_a_saved_chat_reply_is_left_to_its_message():
    _request()
    assert _profile()["totals"]["totalTokens"] == 0


@pytest.mark.parametrize(
    "how",
    [{"unsaved": True}, {"account": INTERNAL}],
    ids = ["title or rewrite", "research or recipe"],
)
def test_studios_own_calls_count_as_activity_but_not_as_api_requests(how):
    _request(**how)
    stats = _profile()
    assert (stats["totals"]["totalTokens"], stats["totals"]["appTokens"]) == (42, 42)
    assert stats["totals"]["apiTokens"] == 0
    today = stats["daily"][-1]
    assert (today["tokens"], today["apiRequests"]) == (42, 0)
    assert stats["models"][0]["tokens"] == 42
    assert _api_page()["requests"] == 0
    (row,) = csv.DictReader(io.StringIO(export_usage_csv(tz_name = "UTC", subject = "me")))
    assert (row["source"], row["total_tokens"]) == (APP, "42")


def test_an_api_request_still_counts_once_and_as_api():
    _request(INTERNAL, via_api_key = True)
    totals = _profile()["totals"]
    assert (totals["totalTokens"], totals["apiTokens"], totals["appTokens"]) == (42, 42, 0)
    assert _api_page()["totalTokens"] == 42


def _streamed(monitor, entry):
    for _ in range(8):
        monitor.append_reply(entry, "word ")


def test_a_stopped_request_counts_what_was_generated():
    _request(INTERNAL, via_api_key = True, status = "cancelled", work = _streamed)
    totals = _api_page()
    assert (totals["inputTokens"], totals["outputTokens"], totals["totalTokens"]) == (10, 10, 20)


def test_a_stopped_request_prefers_the_engines_own_counts():
    def work(monitor, entry):
        _streamed(monitor, entry)
        monitor.set_perf(entry, engine_prompt_tokens = 5000, engine_output_tokens = 8)

    _request(INTERNAL, via_api_key = True, status = "cancelled", work = work)
    totals = _api_page()
    assert (totals["inputTokens"], totals["outputTokens"]) == (5000, 8)


def test_a_known_prompt_keeps_its_count_when_the_reply_is_stopped():
    def work(monitor, entry):
        monitor.set_usage(entry, prompt_tokens = 23)
        _streamed(monitor, entry)

    _request(INTERNAL, via_api_key = True, status = "cancelled", work = work)
    totals = _api_page()
    assert (totals["inputTokens"], totals["outputTokens"], totals["totalTokens"]) == (23, 10, 33)


@pytest.mark.parametrize("status", ["cancelled", "error"])
def test_a_request_that_generated_nothing_is_not_counted(status):
    _request(INTERNAL, via_api_key = True, status = status, work = lambda *_: None)
    assert _profile()["totals"]["totalTokens"] == 0


@pytest.mark.parametrize(
    ("status", "counted"), [("completed", 0), ("cancelled", 42), ("error", 42)]
)
@pytest.mark.parametrize("account", [UI, INTERNAL], ids = ["scheduled task", "research report"])
def test_a_run_counts_here_only_when_no_chat_keeps_its_reply(account, status, counted):
    _request(account, scheduled = True, status = status)
    assert _profile()["totals"]["appTokens"] == counted


@pytest.mark.parametrize(("api_key", "source"), [(True, "api"), (False, "unsloth")])
def test_an_embeddings_request_over_a_connection_counts_once(monkeypatch, api_key, source):
    from core.rag import embed_connection, embeddings
    from routes import inference

    def encode(texts, **_kwargs):
        note_app_usage("/v1/embeddings", "bge", {"prompt_tokens": 6}, "p1")
        return [[1.0]] * len(texts), "tag"

    monkeypatch.setattr(embed_connection, "connection_target", lambda _name: ("p1", "bge"))
    monkeypatch.setattr(embeddings, "encode_with_identity", encode)
    monkeypatch.setattr(embeddings, "max_tokens", lambda _name: None)
    monkeypatch.setattr(embeddings, "token_counter", lambda _name: lambda _text: 6)
    monkeypatch.setattr(inference, "api_monitor", ApiMonitor(terminal_callback = record_api_usage))
    monkeypatch.setattr(inference, "_request_may_use_saved_provider_key", lambda _request: True)
    monkeypatch.setattr(inference, "_request_used_api_key", lambda _request: api_key)

    async def receive():
        await asyncio.sleep(60)

    scope = {"type": "http", "method": "POST", "headers": [], "path": "/v1/embeddings"}
    scope |= {"server": ("127.0.0.1", 80), "query_string": b""}
    body = {"input": "hi"}
    request = inference.Request(scope, receive)
    asyncio.run(inference._studio_embeddings(request, body, "me", "connection:Box/bge"))
    report = usage_report("24h", subject = "me", tz_name = "UTC")
    assert (report["totals"]["requests"], report["totals"]["totalTokens"]) == (1, 6)
    assert usage_report("24h", subject = "me", source = source, tz_name = "UTC")["totals"]["requests"]
    assert report["models"][0]["detail"] == "bge"


def test_a_reported_total_is_never_replaced_by_an_estimate():
    def work(monitor, entry):
        _streamed(monitor, entry)
        monitor.set_usage(entry, prompt_tokens = 7, completion_tokens = 3, total_tokens = 10)

    _request(INTERNAL, via_api_key = True, status = "cancelled", work = work)
    assert _api_page()["totalTokens"] == 10


def test_a_cloud_summary_of_a_long_chat_is_counted():
    async def lines():
        yield 'data: {"choices": [{"delta": {"content": "\\"usage\\""}}]}'
        yield 'data: {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 100}}'
        yield "data: [DONE]"

    async def read():
        return [line async for line in count_app_lines(lines(), "compaction", "gpt")]

    assert len(asyncio.run(read())) == 3
    stats = _profile()
    assert stats["totals"]["appTokens"] == 1000 and stats["models"][0]["id"] == "gpt"


@pytest.mark.parametrize("ours", [True, False])
def test_a_recipes_cloud_calls_are_counted_once(monkeypatch, ours):
    from core.data_recipe import token_meter

    class Facade:
        model_name = "claude"
        model_provider = SimpleNamespace(api_key = "k", endpoint = "https://example.com")

        def completion(self, messages):
            usage = SimpleNamespace(input_tokens = 60, output_tokens = 50, total_tokens = 110)
            return SimpleNamespace(message = SimpleNamespace(content = "row"), usage = usage)

        async def acompletion(self, messages):
            return self.completion(messages)

    module = SimpleNamespace(ModelFacade = Facade)
    monkeypatch.setitem(sys.modules, "data_designer.engine.models.facade", module)
    monkeypatch.setattr(token_meter, "_is_our_key", lambda _key: ours)
    token_meter.install()
    Facade().completion([])
    asyncio.run(Facade().acompletion([]))
    assert _profile()["totals"]["appTokens"] == (0 if ours else 220)


def test_the_estimate_reads_dense_scripts_as_more_tokens():
    assert monitor_module._rough_tokens("abcdefgh") == 2
    assert monitor_module._rough_tokens("你好世界") == 4


@pytest.mark.parametrize(
    ("fields", "state", "unsaved"),
    [
        ({}, {}, True),
        ({"cancel_id": "c"}, {}, False),
        ({"thread_id": "t"}, {}, False),
        ({"temporary_chat": True}, {}, False),
        ({}, {"reply_is_saved": True}, False),
        ({}, {"headers": [(b"x-unsloth-reply-saved", b"1")]}, False),
    ],
)
def test_only_a_reply_no_chat_keeps_is_marked(monkeypatch, fields, state, unsaved):
    from routes import inference

    class Stop(Exception):
        pass

    def stop(**_kwargs):
        raise Stop

    monkeypatch.setattr(inference.usage_cap, "begin_reply", stop)
    payload = inference.ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}], **fields
    )
    scope = {"type": "http", "headers": state.pop("headers", []), "path": "/", "state": state}
    request = inference.Request(scope)

    async def call():
        with pytest.raises(Stop):
            await inference.produce_openai_chat_completions(
                payload, request, "me", cancel_on_disconnect = False
            )
        return unsaved_reply.get()

    assert asyncio.run(call()) is unsaved
