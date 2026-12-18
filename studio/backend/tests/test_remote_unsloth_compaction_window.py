# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Remote Unsloth connection compacts against the window the remote Studio runs, not the GGUF's
native window its listing carries before a load, and an overflow retry lands under the window the
refusal states (#24295)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import routes.inference as ri
from core.inference import cloud_compaction
from core.inference import external_provider as ep_mod

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.inference.context_window import estimate_messages_tokens_conservative  # noqa: E402
from test_external_auto_compaction import (  # noqa: E402
    _ServedWindowHandler,
    _fits,
    _long_chat,
    _proxy,
    _truncations,
)

_MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
_NATIVE = 1_048_576
# What the chat sends today for that model: the native window and 75% of it.
_CLIENT_SIZED = dict(
    context_overflow = "truncate_oldest",
    context_window = _NATIVE,
    compaction_threshold = _NATIVE * 3 // 4,
    compaction_mode = "rolling",
)


def _remote_row(loaded: bool, context_length: int | None = None) -> dict:
    row = {"id": _MODEL, "object": "model", "owned_by": "unsloth", "loaded": loaded}
    if loaded:
        row.update(context_length = context_length, native_context_length = _NATIVE)
    else:
        row.update(native_context_length = _NATIVE, max_context_length = _NATIVE)
    row["status"] = {"value": "loaded" if loaded else "unloaded"}
    return row


class _RemoteStudio(_ServedWindowHandler):
    """A remote Studio: lists its models, answers a chat, and refuses a prompt over its window the
    way context_refusal.describe_oversize words it, counting one token per two characters."""

    window: int = 0
    chat_sizes: list[int] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        tokens = len(json.dumps(body.get("messages") or [])) // 2
        type(self).chat_sizes.append(tokens)
        if self.window and tokens > self.window:
            event = {
                "error": {
                    "message": f"Message too long: {tokens} tokens exceeds the "
                    f"{self.window}-token context window. Try increasing the Context Length.",
                    "code": "context_length_exceeded",
                }
            }
            sse = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
        else:
            sse = (
                'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse)))
        self.end_headers()
        self.wfile.write(sse)


def _remote(models: list[dict], window: int = 0):
    ep_mod._served_windows.clear()
    ep_mod._served_templates.clear()
    ep_mod._ollama_last_windows.clear()
    return type(
        "Remote",
        (_RemoteStudio,),
        {"gets": [], "chat_sizes": [], "models": models, "window": window},
    )


@pytest.fixture(autouse = True)
def _no_remembered_summaries():
    cloud_compaction._memory_summaries.clear()
    yield
    cloud_compaction._memory_summaries.clear()


def test_the_running_window_is_the_loaded_rows_context_length():
    rows = [_remote_row(True, 200_192)]
    assert ep_mod.remote_unsloth_running_window(rows, _MODEL) == 200_192
    assert ep_mod.remote_unsloth_running_window(rows, _MODEL.lower()) == 200_192
    # Before a load the row lists only the GGUF's ceiling, which the remote may never run.
    assert ep_mod.remote_unsloth_running_window([_remote_row(False)], _MODEL) is None
    assert ep_mod.remote_unsloth_running_window(rows, "unsloth/other-model") is None


def test_a_remote_unsloth_chat_compacts_to_the_window_the_remote_runs():
    remote = _remote([_remote_row(True, 8_192)])
    chunks, sent = _proxy(
        "unsloth_studio", _long_chat(), handler = remote, model = _MODEL, **_CLIENT_SIZED
    )
    assert len(sent["messages"]) < len(_long_chat())
    assert sent["messages"][-1]["content"] == "latest question"
    assert _fits(sent, 8_192)
    [truncation] = _truncations(chunks)
    assert truncation["fits"] is True
    assert "/v1/models" in remote.gets


def test_a_remote_unsloth_chat_within_the_running_window_is_sent_whole():
    remote = _remote([_remote_row(True, 200_192)])
    chunks, sent = _proxy(
        "unsloth_studio", _long_chat(), handler = remote, model = _MODEL, **_CLIENT_SIZED
    )
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


def test_a_model_the_remote_has_not_loaded_keeps_the_window_the_chat_sent():
    remote = _remote([_remote_row(False)])
    chunks, sent = _proxy(
        "unsloth_studio", _long_chat(), handler = remote, model = _MODEL, **_CLIENT_SIZED
    )
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


def test_auto_compact_off_never_reads_the_remote_window():
    remote = _remote([_remote_row(True, 8_192)])
    _, sent = _proxy("unsloth_studio", _long_chat(), handler = remote, model = _MODEL)
    assert len(sent["messages"]) == len(_long_chat())
    assert remote.gets == []


def test_an_overflow_retry_lands_under_the_window_the_refusal_states():
    # The refused prompt is well over twice the window, so half of it is still too long.
    chat = _long_chat(turns = 12)
    window = len(json.dumps(chat)) // 2 // 3
    remote = _remote([_remote_row(False)], window = window)
    chunks, _ = _proxy("unsloth_studio", chat, handler = remote, model = _MODEL, **_CLIENT_SIZED)
    assert [c for c in chunks if "error" in c] == []
    refused, resent = remote.chat_sizes
    assert refused > 2 * window
    assert resent <= window
    [truncation] = _truncations(chunks)
    assert truncation["dropped_messages"] > 0


@pytest.mark.parametrize(
    ("text", "counts"),
    [
        (
            "Message too long: 613830 tokens exceeds the 200192-token context window. Try",
            (613_830, 200_192),
        ),
        (
            '{"type":"exceed_context_size_error","n_prompt_tokens":5000,"n_ctx":4096}',
            (5_000, 4_096),
        ),
        (
            "This model's maximum context length is 32768 tokens. However, you requested "
            "40000 tokens (39000 in the messages, 1000 in the completion).",
            (40_000, 32_768),
        ),
        ("prompt is too long: 210000 tokens > 200000 maximum", (210_000, 200_000)),
        ("context length exceeded", None),
    ],
)
def test_the_refusal_counts_are_read_from_each_servers_wording(text, counts):
    assert cloud_compaction.overflow_counts(text) == counts


def test_stated_counts_try_the_trigger_for_that_window_first():
    # Our count of the refused prompt is 300k; the server counted 600k against a 200k window.
    probes = ri._overflow_retry_thresholds(300_000, None, (600_000, 200_000))
    unstated = ri._overflow_retry_thresholds(300_000, None)
    assert unstated[0] == 150_000
    # Capped first; the old probes stay behind it for a latest turn too large to fit under it.
    assert probes == [75_000] + unstated


@pytest.mark.parametrize(
    ("error", "counts"),
    [
        (
            {
                "code": 400,
                "message": "the request exceeds the available context size, try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": 5000,
                "n_ctx": 4096,
            },
            (5_000, 4_096),
        ),
        (
            {
                "message": "Message too long: 613830 tokens exceeds the 200192-token context window.",
                "code": "context_length_exceeded",
            },
            (613_830, 200_192),
        ),
    ],
)
def test_a_refusal_lines_structured_counts_reach_the_refit(error, counts):
    token = cloud_compaction._refusal_line.set(f"data: {json.dumps({'error': error})}")
    try:
        assert cloud_compaction.refused_overflow_counts() == counts
    finally:
        cloud_compaction._refusal_line.reset(token)


class _LlamaServer(_RemoteStudio):
    """llama-server: refuses an over-window prompt with HTTP 400, its counts only as fields."""

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        tokens = len(json.dumps(body.get("messages") or [])) // 2
        type(self).chat_sizes.append(tokens)
        if tokens <= self.window:
            status, kind = 200, "text/event-stream"
            raw = (
                'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}'
                "\n\ndata: [DONE]\n\n"
            ).encode()
        else:
            status, kind = 400, "application/json"
            error = {
                "code": 400,
                "message": "the request exceeds the available context size, try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": tokens,
                "n_ctx": self.window,
            }
            raw = json.dumps({"error": error}).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_an_http_400_overflow_retry_lands_under_llama_servers_stated_window():
    chat = _long_chat(turns = 12)
    window = len(json.dumps(chat)) // 2 // 3
    server = type(
        "Llama",
        (_LlamaServer,),
        {"gets": [], "chat_sizes": [], "models": [], "window": window},
    )
    ep_mod._served_windows.clear()
    chunks, _ = _proxy("llama_cpp", chat, handler = server, model = "m", **_CLIENT_SIZED)
    assert [c for c in chunks if "error" in c] == []
    refused, resent = server.chat_sizes
    assert refused > 2 * window
    assert resent <= window


@pytest.mark.parametrize("share", [1.1, 1.2])
def test_the_connections_own_token_threshold_stands_within_the_running_window(share):
    tokens = estimate_messages_tokens_conservative(_long_chat())
    window, threshold = int(tokens * 1.2), int(tokens * share)
    remote = _remote([_remote_row(True, window)])
    chunks, sent = _proxy(
        "unsloth_studio",
        _long_chat(),
        handler = remote,
        model = _MODEL,
        context_overflow = "truncate_oldest",
        context_window = window,
        compaction_threshold = threshold,
        compaction_uncapped = True,
        compaction_mode = "rolling",
    )
    # 75% of the window is below this chat; the connection's own count is above it.
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


def test_a_percent_setting_is_recomputed_against_the_running_window():
    tokens = estimate_messages_tokens_conservative(_long_chat())
    native, window = tokens * 10, int(tokens * 1.2)
    remote = _remote([_remote_row(True, window)])
    _, sent = _proxy(
        "unsloth_studio",
        _long_chat(),
        handler = remote,
        model = _MODEL,
        context_overflow = "truncate_oldest",
        context_window = native,
        compaction_threshold = native * 11 // 100,
        compaction_percent = 11,
        compaction_uncapped = True,
        compaction_mode = "rolling",
    )
    # 11% of the native window would hold this chat; 11% of the running one does not.
    assert len(sent["messages"]) < len(_long_chat())
    assert _fits(sent, window)
