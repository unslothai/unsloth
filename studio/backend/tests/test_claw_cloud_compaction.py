# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import threading
import uuid

import pytest
from fastapi import FastAPI

from core.claw import engine
from storage import providers_db, studio_db

from .test_external_auto_compaction import _is_summary_call, _long_chat, _run
from .test_claw_service import fresh_provider_clients  # noqa: F401
from .test_external_provider_sampling_over_the_wire import _Handler, _Server


@pytest.mark.parametrize(
    "saved, expected",
    [
        ({}, {"context_window": 8000, "compaction_threshold": 6000}),
        (
            {"auto_compact_percent": 90, "auto_compact_percent_by_model": {"m": 50}},
            {
                "context_window": 8000,
                "compaction_percent": 50,
                "compaction_threshold": 4000,
                "compaction_uncapped": True,
            },
        ),
        (
            {"auto_compact_tokens": 9000, "compaction_mode": "rolling"},
            {
                "context_window": 8000,
                "compaction_threshold": 8000,
                "compaction_uncapped": True,
                "compaction_mode": "rolling",
            },
        ),
    ],
)
def test_a_connection_compacts_where_its_settings_say(monkeypatch, saved, expected):
    monkeypatch.setattr("routes.providers.cached_catalog_chat_context", lambda *_: 8000)
    assert engine.connection_compaction({"provider_type": "openrouter", **saved}, "m") == expected


def test_an_unknown_window_leaves_the_limit_to_the_server(monkeypatch):
    monkeypatch.setattr("routes.providers.cached_catalog_chat_context", lambda *_: None)
    assert engine.connection_compaction({"provider_type": "custom"}, "m") == {}


class _Cloud(_Handler):
    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        text = "## Goal\nEarlier questions." if _is_summary_call(body) else "ok"
        sse = "".join(
            f"data: {json.dumps({'choices': [choice]})}\n\n"
            for choice in (
                {"index": 0, "delta": {"content": text}},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            )
        )
        data = (sse + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


TOOLS = {
    "enable_tools": True,
    "enabled_tools": ["web_search", "search_conversation"],
    "run_tools_locally": True,
    "permission_mode": "off",
}


@pytest.mark.parametrize("tool_fields", [{"enable_tools": False}, TOOLS])
def test_a_long_cloud_conversation_is_summarised_once_not_sent_whole(monkeypatch, tool_fields):
    monkeypatch.setattr("routes.providers.cached_catalog_chat_context", lambda *_: 8000)
    provider, thread = uuid.uuid4().hex, uuid.uuid4().hex
    studio_db.upsert_chat_thread(
        {"id": thread, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    messages = _long_chat()
    with _Server(handler = _Cloud) as server:
        providers_db.create_provider(provider, "openrouter", "Cloud", server.base_url)

        def turn(history):
            results = []

            async def go():
                results.append(
                    await engine.run_turn(
                        FastAPI(),
                        run_id = uuid.uuid4().hex,
                        owner_subject = "unsloth",
                        messages = history,
                        tool_fields = tool_fields,
                        model = f"external::{provider}::m",
                        timezone = "UTC",
                        cancel_event = threading.Event(),
                        timeout_s = 60,
                        extra_fields = {"thread_id": thread, "context_overflow": "truncate_oldest"},
                    )
                )

            server.bodies.clear()
            _run(go)
            return results[0], [_is_summary_call(body) for body in server.bodies]

        result, calls = turn(messages)
        sent = server.bodies[-1]["messages"]
        assert result.content == "ok"
        assert any(calls) and not calls[-1]
        assert len(sent) < len(messages) and "latest question" in str(sent[-1]["content"])
        assert result.replay["contextTruncation"]["summarized"] is True

        reply = {"role": "assistant", "content": "ok"}
        assert turn([*messages, reply, {"role": "user", "content": "next"}])[1] == [False]
