# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
from io import BytesIO

import pytest

pytest.importorskip("torch")

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
import routes.inference as inference_route  # noqa: E402

from .llama_backend_double import FakeLlamaCppBackend  # noqa: E402


def _png_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _openai_image():
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png_b64()}"}}


def _anthropic_image():
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _png_b64()},
    }


class _TextOnlyGguf(FakeLlamaCppBackend):
    supports_tool_passthrough = True
    context_length = 4096

    def __init__(self):
        self.dispatched: list[list[dict]] = []

    def generate_chat_completion(self, **kwargs):
        self.dispatched.append(kwargs["messages"])
        yield "hi"
        yield {"type": "metadata", "usage": {}, "timings": {}}

    generate_chat_completion_with_tools = generate_chat_completion

    def count_chat_tokens(self, *_a, **_k):
        return 10


def _client(
    monkeypatch,
    backend,
    switches = None,
):
    async def _switch(*_a, **kwargs):
        if switches is not None:
            switches.append(kwargs)

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_maybe_auto_switch_model", _switch)
    monkeypatch.setattr(inference_route, "current_date_prompt_line", lambda **_k: "")
    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(
        app, raise_server_exceptions = False, headers = {"X-Unsloth-Omit-Earlier-Images": "true"}
    )


def _has_image(messages) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(p.get("type") in ("image_url", "image") for p in m["content"])
        for m in messages
    )


def _followup_after_image(**fields):
    return {
        "model": "test/model.gguf",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What color?"}, _openai_image()]},
            {"role": "assistant", "content": "Red"},
            {"role": "user", "content": "Thanks, now say hi"},
        ],
        **fields,
    }


@pytest.mark.parametrize("stream", [False, True])
def test_text_only_gguf_answers_a_followup_after_an_earlier_image(monkeypatch, stream):
    backend = _TextOnlyGguf()
    r = _client(monkeypatch, backend).post(
        "/v1/chat/completions", json = _followup_after_image(stream = stream)
    )

    assert r.status_code == 200, r.text
    [messages] = backend.dispatched
    assert not _has_image(messages)
    assert [m["role"] for m in messages if m["role"] != "system"] == ["user", "assistant", "user"]
    assert "What color?" in str(messages)


@pytest.mark.parametrize("latest_image", [False, True])
def test_auto_switch_to_a_text_only_gguf_needs_vision_only_for_a_new_image(
    monkeypatch, latest_image
):
    monkeypatch.setattr(inference_route, "_automatic_model_load_may_run", lambda: True)
    body = _followup_after_image()
    if latest_image:
        body["messages"][-1]["content"] = [{"type": "text", "text": "And this?"}, _openai_image()]
    switches = []
    _client(monkeypatch, _TextOnlyGguf(), switches).post("/v1/chat/completions", json = body)

    assert switches[0]["require_vision"]
    assert switches[0]["tool_images_only"] is not latest_image


def test_client_tool_passthrough_drops_earlier_images_on_text_only_gguf(monkeypatch):
    seen = []

    async def _passthrough(_backend, payload, *_a, **_k):
        seen.append([m.model_dump(exclude_none = True) for m in payload.messages])
        return JSONResponse({"ok": True})

    monkeypatch.setattr(inference_route, "_openai_passthrough_non_streaming", _passthrough)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = _client(monkeypatch, _TextOnlyGguf()).post(
        "/v1/chat/completions", json = _followup_after_image(tools = tools)
    )

    assert r.status_code == 200, r.text
    assert seen and not _has_image(seen[0])


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": [{"type": "text", "text": "What color?"}, _openai_image()]}],
        [
            {"role": "user", "content": [_openai_image()]},
            {"role": "user", "content": "What color?"},
        ],
    ],
)
def test_text_only_gguf_still_refuses_an_image_in_the_latest_turn(monkeypatch, messages):
    backend = _TextOnlyGguf()
    r = _client(monkeypatch, backend).post(
        "/v1/chat/completions", json = {"model": "test/model.gguf", "messages": messages}
    )

    assert r.status_code == 400, r.text
    assert "does not support vision" in r.text
    assert backend.dispatched == []


def test_anthropic_messages_answer_a_followup_after_an_earlier_image(monkeypatch):
    backend = _TextOnlyGguf()
    switches = []
    r = _client(monkeypatch, backend, switches).post(
        "/v1/messages",
        json = {
            "model": "test/model.gguf",
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "What color?"}, _anthropic_image()],
                },
                {"role": "assistant", "content": "Red"},
                {"role": "user", "content": "Thanks, now say hi"},
            ],
        },
    )

    assert r.status_code == 200, r.text
    [messages] = backend.dispatched
    assert not _has_image(messages)
    assert switches[0]["require_vision"] and switches[0]["tool_images_only"]


def test_direct_api_keeps_the_vision_requirement_by_default(monkeypatch):
    backend = _TextOnlyGguf()
    client = _client(monkeypatch, backend)
    del client.headers["X-Unsloth-Omit-Earlier-Images"]
    response = client.post("/v1/chat/completions", json = _followup_after_image())
    assert response.status_code == 400
    assert not backend.dispatched


def test_trailing_assistant_image_is_not_history(monkeypatch):
    backend = _TextOnlyGguf()
    body = _followup_after_image()
    body["messages"].append({"role": "assistant", "content": [_openai_image()]})
    response = _client(monkeypatch, backend).post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert not backend.dispatched


@pytest.mark.parametrize("permission_mode", ["off", "ask"])
def test_anthropic_server_tools_after_omitting_history(monkeypatch, permission_mode):
    backend = _TextOnlyGguf()
    backend.supports_tools = True
    selected = []

    def with_tools(**kwargs):
        selected.extend(tool["function"]["name"] for tool in kwargs["tools"])
        backend.dispatched.append(kwargs["messages"])
        yield {"type": "content", "text": "hi"}

    monkeypatch.setattr(backend, "generate_chat_completion_with_tools", with_tools)
    r = _client(monkeypatch, backend).post(
        "/v1/messages",
        json = {
            "model": "test/model.gguf",
            "max_tokens": 16,
            "permission_mode": permission_mode,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {"role": "user", "content": [_anthropic_image()]},
                {"role": "assistant", "content": "Red"},
                {"role": "user", "content": "Look it up"},
            ],
        },
    )
    if permission_mode == "ask":
        assert r.status_code == 400, r.text
        assert "permission_mode" in r.text
        assert not backend.dispatched
    else:
        assert r.status_code == 200, r.text
        assert "web_search" in selected
        assert not _has_image(backend.dispatched[0])


def test_image_only_assistant_reply_keeps_the_turn(monkeypatch):
    backend = _TextOnlyGguf()
    body = _followup_after_image()
    body["messages"][1] = {"role": "assistant", "content": [_openai_image()]}
    r = _client(monkeypatch, backend).post("/v1/chat/completions", json = body)

    assert r.status_code == 200, r.text
    [messages] = backend.dispatched
    assert not _has_image(messages)
    assert [m["role"] for m in messages if m["role"] != "system"] == ["user", "assistant", "user"]


def test_image_only_assistant_reply_survives_the_passthrough_sentinel_drop():
    # response_format / tool passthrough drops empty assistants without coalescing users.
    body = _followup_after_image()
    body["messages"][1] = {"role": "assistant", "content": [_openai_image()]}
    request = inference_route.ChatCompletionRequest(**body)
    assert inference_route._omit_earlier_turn_images(request.messages)
    kept = inference_route._drop_empty_assistant_sentinels(
        [m.model_dump(exclude_none = True) for m in request.messages]
    )
    assert [m["role"] for m in kept] == ["user", "assistant", "user"]


def test_anthropic_image_only_assistant_reply_keeps_the_turn(monkeypatch):
    backend = _TextOnlyGguf()
    r = _client(monkeypatch, backend).post(
        "/v1/messages",
        json = {
            "model": "test/model.gguf",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "Draw a red square"},
                {"role": "assistant", "content": [_anthropic_image()]},
                {"role": "user", "content": "Thanks, now say hi"},
            ],
        },
    )

    assert r.status_code == 200, r.text
    [messages] = backend.dispatched
    assert [m["role"] for m in messages if m["role"] != "system"] == ["user", "assistant", "user"]
