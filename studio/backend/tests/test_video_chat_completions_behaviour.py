# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests clip refusals on the wire, since video_url and video_base64 must refuse identically."""

from __future__ import annotations

from types import SimpleNamespace

import json
import re

import httpx
import pytest

pytest.importorskip("torch")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
import routes.inference as inference_route  # noqa: E402

from .llama_backend_double import FakeLlamaCppBackend  # noqa: E402

_CLIP_B64 = "AAAAGGZ0eXBtcDQy"  # a bare mp4 box header
_DATA_URI = f"data:video/mp4;base64,{_CLIP_B64}"
_REMOTE = "https://example.com/clip.mp4"


class _VideoGguf(FakeLlamaCppBackend):
    """A loaded GGUF whose llama-server /props reported ``modalities.video``."""

    is_vision = True
    _has_video_input = True

    def __init__(
        self,
        *,
        has_video = True,
        needs_ffmpeg = False,
    ):
        self._has_video_input = has_video
        self._video_needs_ffmpeg = needs_ffmpeg
        self.dispatched: list[dict] = []

    def generate_chat_completion(self, **kwargs):
        self.dispatched.append(kwargs)
        yield "ok"
        yield {"type": "metadata", "usage": {}, "timings": {}}


def _no_gguf():
    """The resident backend is transformers or MLX, so ``using_gguf`` is False."""
    return SimpleNamespace(
        is_loaded = False, supports_tools = False, is_vision = False, context_length = None
    )


def _client(
    monkeypatch,
    backend = None,
    *,
    prefix = "/v1",
):
    async def _no_switch(*_a, **_k):
        return None

    monkeypatch.setattr(
        inference_route, "get_llama_cpp_backend", lambda: backend if backend else _no_gguf()
    )
    monkeypatch.setattr(inference_route, "_maybe_auto_switch_model", _no_switch)

    app = FastAPI()
    app.include_router(inference_route.router, prefix = prefix)
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app, raise_server_exceptions = False)


def _part_body(
    *urls,
    text = "what happens here?",
    **extra,
):
    parts = [{"type": "video_url", "video_url": {"url": u}} for u in urls]
    parts.append({"type": "text", "text": text})
    return {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [{"role": "user", "content": parts}],
        **extra,
    }


def _field_body(
    clip = _DATA_URI,
    text = "what happens here?",
    **extra,
):
    return {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
        "video_base64": clip,
        **extra,
    }


def _detail(response) -> str:
    """Extracts the message from a detail or error body; falls back to raw text, e.g. SSE."""
    try:
        body = response.json()
    except ValueError:
        return response.text
    if not isinstance(body, dict):
        return str(body)
    detail = body.get("detail", body)
    if isinstance(detail, dict):
        return str(detail.get("error", detail).get("message", detail))
    return str(detail)


def _sent_parts(backend, index = -1):
    """Parts of a dispatched user turn. A system turn is prepended, so index from the user ones."""
    user_turns = [
        m
        for m in backend.dispatched[0]["messages"]
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]
    return user_turns[index]["content"]


def _sent_media(backend):
    """Every input_video part across every dispatched turn, in order."""
    return [
        part
        for message in backend.dispatched[0]["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "input_video"
    ]


@pytest.mark.parametrize(
    "url, expected",
    [
        (_DATA_URI, {"data": _CLIP_B64}),
        # llama.cpp's base64 decoder takes the body alone, not the header.
        (f"DATA:video/mp4;BASE64,{_CLIP_B64}", {"data": _CLIP_B64}),
        ("data:video/webm;base64,REVG", {"data": "REVG"}),
        (_CLIP_B64, {"data": _CLIP_B64}),
    ],
)
def test_a_clip_reaches_llama_server_as_input_video(monkeypatch, url, expected):
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        response = client.post("/v1/chat/completions", json = _part_body(url))
    assert response.status_code == 200
    assert _sent_media(backend) == [{"type": "input_video", "input_video": expected}]


def test_the_translated_part_is_the_only_video_key_left(monkeypatch):
    """llama-server refuses video_url; it accepts only image_url, input_audio and input_video."""
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        client.post("/v1/chat/completions", json = _part_body(_DATA_URI))
    types = [p.get("type") for p in _sent_parts(backend)]
    assert "video_url" not in types
    assert len(_sent_media(backend)) == 1


def test_the_text_of_the_turn_survives_translation(monkeypatch):
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        client.post("/v1/chat/completions", json = _part_body(_DATA_URI, text = "what colour?"))
    texts = [p["text"] for p in _sent_parts(backend) if p.get("type") == "text"]
    assert any(
        re.fullmatch(r"(\[Current date: \d{4}-\d{2}-\d{2}\]\n\n)?what colour\?", t) for t in texts
    ), texts


def test_every_clip_in_a_turn_is_translated(monkeypatch):
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        client.post(
            "/v1/chat/completions", json = _part_body(_DATA_URI, "data:video/webm;base64,REVG")
        )
    assert [p["input_video"] for p in _sent_media(backend)] == [
        {"data": _CLIP_B64},
        {"data": "REVG"},
    ]


def test_a_clip_in_an_older_turn_is_translated_too(monkeypatch):
    """_inject_video_part only touches the newest user turn; older clips would stay video_url."""
    backend = _VideoGguf()
    body = {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [
            {"role": "user", "content": [{"type": "video_url", "video_url": {"url": _DATA_URI}}]},
            {"role": "assistant", "content": "a red square"},
            {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
        ],
    }
    with _client(monkeypatch, backend) as client:
        client.post("/v1/chat/completions", json = body)
    assert _sent_parts(backend, 0)[0]["type"] == "input_video"
    assert len(_sent_media(backend)) == 1


def test_the_legacy_field_still_rides_the_newest_user_turn(monkeypatch):
    """Backwards compatibility: the spelling the Studio frontend sends is unchanged."""
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        response = client.post("/v1/chat/completions", json = _field_body())
    assert response.status_code == 200
    assert _sent_parts(backend)[-1] == {"type": "input_video", "input_video": {"data": _CLIP_B64}}


def test_both_spellings_of_the_same_clip_produce_the_same_wire_shape(monkeypatch):
    """The invariant the whole change rests on, asserted on the dispatched body itself."""
    part_backend, field_backend = _VideoGguf(), _VideoGguf()
    with _client(monkeypatch, part_backend) as client:
        client.post("/v1/chat/completions", json = _part_body(_DATA_URI))
    with _client(monkeypatch, field_backend) as client:
        client.post("/v1/chat/completions", json = _field_body())

    assert _sent_media(part_backend) == _sent_media(field_backend)


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_a_gguf_without_a_video_projector_refuses_either_spelling(monkeypatch, body):
    with _client(monkeypatch, _VideoGguf(has_video = False)) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert "cannot take video input" in _detail(response)


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_a_video_model_without_ffmpeg_is_refused_naming_ffmpeg(monkeypatch, body):
    backend = _VideoGguf(has_video = False, needs_ffmpeg = True)
    with _client(monkeypatch, backend) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert "ffmpeg and ffprobe were not found" in _detail(response)
    assert "--video-ffmpeg-dir" in _detail(response)
    assert backend.dispatched == []


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_a_non_gguf_backend_is_offered_the_clip_rather_than_refused_outright(monkeypatch, body):
    """A blanket not using_gguf refusal would break working MLX and transformers video on macOS."""
    reached: list[dict] = []

    def _gate(payload, model_info):
        reached.append(model_info)
        return [_CLIP_B64]

    monkeypatch.setattr(
        inference_route,
        "get_inference_backend",
        lambda: SimpleNamespace(
            active_model_name = "mlx-model",
            models = {"mlx-model": {"is_vision": True, "has_video_input": True}},
        ),
    )
    monkeypatch.setattr(inference_route, "_local_video_clips", _gate)
    with _client(monkeypatch, None) as client:
        response = client.post("/v1/chat/completions", json = body)

    # A blanket refusal placed after the gate still lets the gate run.
    assert reached == [{"is_vision": True, "has_video_input": True}]
    assert "only supported on a local GGUF model" not in _detail(response)
    assert inference_route._VIDEO_INPUT_REFUSAL not in _detail(response)


def test_the_non_gguf_gate_reads_both_spellings(monkeypatch):
    """_local_video_clips predates the part, so left reading payload.video_base64 alone it would
    hand an MLX model nothing while the legacy field worked."""
    from models.inference import ChatCompletionRequest

    info = {"is_vision": True, "has_video_input": True}
    field = ChatCompletionRequest(model = "m", messages = [], video_base64 = _DATA_URI)
    part = ChatCompletionRequest.model_validate(_part_body(_DATA_URI))
    assert inference_route._local_video_clips(field, info) == [_CLIP_B64]
    assert inference_route._local_video_clips(part, info) == [_CLIP_B64]


def test_a_non_gguf_backend_without_video_refuses_by_name():
    from fastapi import HTTPException
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest.model_validate(_part_body(_DATA_URI))
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(payload, {"is_vision": True})
    assert exc.value.status_code == 400
    assert exc.value.detail == inference_route._VIDEO_INPUT_REFUSAL
    assert "MLX" in inference_route._VIDEO_INPUT_REFUSAL


def test_every_clip_is_served_in_request_order_on_a_non_gguf_backend():
    """GGUF forwards every clip, so the non-GGUF path must too rather than serve one; the
    request-wide count and size caps still apply, since the pre-switch check may not have run."""
    from fastapi import HTTPException
    from models.inference import ChatCompletionRequest

    info = {"is_vision": True, "has_video_input": True}
    second = "BBBBGGZ0eXBtcDQy"
    two = ChatCompletionRequest.model_validate(
        _part_body(_DATA_URI, f"data:video/mp4;base64,{second}")
    )
    assert inference_route._local_video_clips(two, info) == [_CLIP_B64, second]

    both = ChatCompletionRequest.model_validate(
        _part_body(f"data:video/mp4;base64,{second}", **{"video_base64": _DATA_URI})
    )
    assert inference_route._local_video_clips(both, info) == [_CLIP_B64, second]

    too_many = ChatCompletionRequest.model_validate(
        _part_body(*[_DATA_URI] * (inference_route._MAX_VIDEO_CLIPS_PER_REQUEST + 1))
    )
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(too_many, info)
    assert exc.value.status_code == 400 and "Too many videos" in exc.value.detail

    half = "data:video/mp4;base64," + "A" * (inference_route._MAX_VIDEO_B64_CHARS // 2 + 10)
    oversized = ChatCompletionRequest.model_validate(_part_body(half, half))
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(oversized, info)
    assert exc.value.status_code == 413


def test_an_unsupported_scheme_is_refused_on_the_non_gguf_path_too():
    """Auto-switch off skips the pre-switch check, so file-scheme clips were decoded as base64."""
    from fastapi import HTTPException
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest.model_validate(_part_body("file:///etc/passwd"))
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(payload, {"is_vision": True, "has_video_input": True})
    assert exc.value.status_code == 400
    assert "Unsupported video URL scheme" in exc.value.detail


def test_admission_compacts_a_clip_after_translation_too():
    """Recosting runs after translation; matching video_url alone priced clips as dense text."""
    import copy

    big = "data:video/mp4;base64," + "A" * 40_000
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": big}},
                {"type": "text", "text": "hi"},
            ],
        }
    ]

    translated = copy.deepcopy(msgs)
    inference_route._translate_video_parts(translated)
    before, _ = inference_route._openai_llama_admission_messages_for_estimate(copy.deepcopy(msgs))
    after, _ = inference_route._openai_llama_admission_messages_for_estimate(translated)

    assert "A" * 40_000 not in str(after)
    assert abs(len(str(after)) - len(str(before))) < 200


def test_a_remote_clip_is_refused_on_a_non_gguf_backend():
    """Only llama-server fetches URLs; transformers and MLX need bytes, not the URL text."""
    from fastapi import HTTPException
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest.model_validate(_part_body(_REMOTE))
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(payload, {"is_vision": True, "has_video_input": True})
    assert exc.value.status_code == 400
    assert "Remote video URLs are not supported" in exc.value.detail


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "ftp://example.com/clip.mp4",
        "gopher://example.com/clip.mp4",
    ],
)
def test_an_unsupported_scheme_is_refused_by_name(monkeypatch, url):
    """Refuse unsupported URL schemes here: handle_media honours file:// under --media-path."""
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body(url))
    assert response.status_code == 400
    assert "Unsupported video URL scheme" in _detail(response)


def test_a_bare_path_is_refused_without_naming_a_scheme(monkeypatch):
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body("/tmp/clip.mp4"))
    assert response.status_code == 200


def test_bare_base64_is_not_mistaken_for_a_scheme(monkeypatch):
    """Only ':' marks a scheme (not in base64); scanning the whole string refuses real clips."""
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        response = client.post("/v1/chat/completions", json = _part_body("QUJDREVGR0hJSktM"))
    assert response.status_code == 200
    assert _sent_media(backend) == [
        {"type": "input_video", "input_video": {"data": "QUJDREVGR0hJSktM"}}
    ]


def test_an_oversized_clip_is_refused_in_either_spelling():
    """On the shared rule rather than over HTTP, since the body would be 85 MB of JSON. The
    ordering guarantee is pinned in test_video_attachment_part.py."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _MAX_VIDEO_B64_CHARS

    over = "data:video/mp4;base64," + "A" * (_MAX_VIDEO_B64_CHARS + 1)
    for payload in (
        ChatCompletionRequest.model_validate(_part_body(over)),
        ChatCompletionRequest.model_validate(_field_body(over)),
    ):
        assert inference_route._request_video_rejection(payload)[0] == 413


def test_a_clip_of_exactly_the_cap_is_admitted():
    """The boundary the cap exists to allow: refusing it would reject a file the composer offers."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _MAX_VIDEO_B64_CHARS

    at_cap = "data:video/mp4;base64," + "A" * _MAX_VIDEO_B64_CHARS
    payload = ChatCompletionRequest.model_validate(_part_body(at_cap))
    assert inference_route._request_video_rejection(payload) is None


def test_a_data_uri_with_no_payload_is_refused(monkeypatch):
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body("data:video/mp4;base64,"))
    assert response.status_code == 400
    assert "Could not read the provided video file" in _detail(response)


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_an_external_provider_refuses_either_spelling(monkeypatch, body):
    """The allowlist rebuild drops a clip, so the provider answers a prompt never sent."""
    body = {**body, "provider_type": "openai", "provider_api_key": "sk-test"}
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert response.json()["detail"] == inference_route._VIDEO_INPUT_REFUSAL


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
@pytest.mark.parametrize("provider_type", ["custom", "vllm"])
def test_a_custom_connection_is_handed_the_clip_like_an_image(monkeypatch, body, provider_type):
    import httpx
    from core.inference import external_provider as ep_mod
    from .test_external_provider_sampling_over_the_wire import _Server

    monkeypatch.setattr(ep_mod, "_http_client", httpx.AsyncClient(trust_env = False))
    with _Server() as server, _client(monkeypatch, _VideoGguf()) as client:
        body = {
            **body,
            "stream": True,
            "provider_type": provider_type,
            "provider_base_url": server.base_url,
        }
        response = client.post("/v1/chat/completions", json = body)
        assert response.status_code == 200, response.text
        sent = server.bodies[-1]["messages"][-1]["content"]
    assert {"type": "video_url", "video_url": {"url": _DATA_URI}} in sent
    assert {"type": "text", "text": "what happens here?"} in sent


@pytest.mark.parametrize(
    "connection",
    [
        {"provider_type": "anthropic"},
        {"provider_type": "custom", "provider_api_type": "responses"},
    ],
)
def test_a_connection_that_cannot_place_a_clip_still_refuses_it(monkeypatch, connection):
    body = {**_field_body(), **connection, "provider_base_url": "http://127.0.0.1:9/v1"}
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert response.json()["detail"] == inference_route._VIDEO_INPUT_REFUSAL


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_token_counting_refuses_either_spelling(monkeypatch, body):
    """llama-server samples the frames at completion time, so counting here undercounts."""
    body = {k: v for k, v in body.items() if k != "stream"}
    with _client(monkeypatch, _VideoGguf(), prefix = "") as client:
        response = client.post("/chat/count_tokens", json = body)
    assert response.status_code == 503
    assert "video" in _detail(response)


@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_the_speech_route_refuses_a_clip_rather_than_speaking_past_it(monkeypatch, body):
    """/audio/generate keeps only text, so without this the clip was dropped in silence.
    Registering video_url as a known tag removed the unknown-part guard that covered it."""
    body = {k: v for k, v in body.items() if k != "stream"}
    with _client(monkeypatch, _VideoGguf(), prefix = "") as client:
        response = client.post("/audio/generate", json = body)
    assert response.status_code == 400
    assert "Video input is not supported here" in _detail(response)


def test_the_speech_route_still_speaks_a_plain_text_turn(monkeypatch):
    """The control for the refusal above: it must not swallow ordinary requests."""
    body = {"model": "default", "messages": [{"role": "user", "content": "read this out"}]}
    with _client(monkeypatch, _VideoGguf(), prefix = "") as client:
        response = client.post("/audio/generate", json = body)
    assert "Video input is not supported here" not in _detail(response)


_CLIENT_TOOL = {
    "type": "function",
    "function": {"name": "cut_scene", "parameters": {"type": "object", "properties": {}}},
}


class _ToolGguf(_VideoGguf):
    supports_tools = True
    base_url = "http://llama.test"
    context_length = 8192

    def _request_reasoning_kwargs(self, *_args, **_kwargs):
        return None


def _capture_upstream(monkeypatch):
    """The bodies the tool path sends to llama-server."""
    sent = []

    async def _post(_self, body, **_kwargs):
        sent.append(json.loads(json.dumps(body)))
        reply = {"role": "assistant", "content": "ok"}
        return httpx.Response(
            200, json = {"choices": [{"index": 0, "message": reply, "finish_reason": "stop"}]}
        )

    monkeypatch.setattr(inference_route._LlamaUpstream, "post", _post)
    return sent


_GUIDED = {"response_format": {"type": "json_object"}}


@pytest.mark.parametrize("extra", [{"tools": [_CLIENT_TOOL]}, _GUIDED])
@pytest.mark.parametrize("body", [_part_body(_DATA_URI), _field_body()])
def test_a_clip_reaches_llama_server_beside_client_tools(monkeypatch, body, extra):
    """#24921: agents watch a video and call their own tools in one conversation."""
    sent = _capture_upstream(monkeypatch)
    with _client(monkeypatch, _ToolGguf()) as client:
        response = client.post("/v1/chat/completions", json = {**body, **extra})
    assert response.status_code == 200, response.text
    (request,) = sent
    parts = [m for m in request["messages"] if m["role"] == "user"][-1]["content"]
    videos = [p for p in parts if p["type"] != "text"]
    assert videos == [{"type": "input_video", "input_video": {"data": _CLIP_B64}}]
    assert "what happens here?" in [p.get("text") for p in parts]
    assert "video_base64" not in request
    if "tools" in extra:
        assert request["tools"][0]["function"]["name"] == "cut_scene"


def test_an_earlier_clip_stays_on_its_turn_after_a_tool_call(monkeypatch):
    sent = _capture_upstream(monkeypatch)
    call = {"id": "c1", "type": "function", "function": {"name": "cut_scene", "arguments": "{}"}}
    body = {
        **_part_body(_DATA_URI),
        "tools": [_CLIENT_TOOL],
    }
    body["messages"] = [
        *body["messages"],
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "cut at 3s"},
    ]
    with _client(monkeypatch, _ToolGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 200, response.text
    turns = [m for m in sent[0]["messages"] if m["role"] != "system"]
    assert [m["role"] for m in turns] == ["user", "assistant", "tool"]
    assert turns[0]["content"][0]["type"] == "input_video"


def test_the_tool_path_shrinks_a_clip_once(monkeypatch):
    sent = _capture_upstream(monkeypatch)
    shrunk = []

    async def _shrink(clip, _backend):
        shrunk.append(clip)
        return "U01BTEw="

    monkeypatch.setattr(inference_route, "_shrink_clip_for_llama", _shrink)
    with _client(monkeypatch, _ToolGguf()) as client:
        response = client.post(
            "/v1/chat/completions", json = _part_body(_DATA_URI, tools = [_CLIENT_TOOL])
        )
    assert response.status_code == 200, response.text
    assert shrunk == [_CLIP_B64]
    assert sent[0]["messages"][-1]["content"][0]["input_video"] == {"data": "U01BTEw="}


@pytest.mark.parametrize(
    "extra, budget, priced",
    [({}, 510, 1), ({"enable_thinking": False}, None, 0), ({"grammar": 'root ::= "a"'}, None, 0)],
)
def test_the_thinking_budget_counts_a_clip_by_its_tokens(monkeypatch, extra, budget, priced):
    """By its base64 length, a 1 MB clip would fill the window and leave no room to think."""
    counted = []

    class _ThinkingGguf(_ToolGguf):
        supports_reasoning = True

        def _request_reasoning_kwargs(self, enable_thinking, *_args, **_kwargs):
            return {"enable_thinking": enable_thinking is not False}

        def count_chat_tokens(self, *_args, **_kwargs):
            return 10

        def video_tokens(self, clip):
            counted.append(clip)
            return 500

        def _window_thinking_budget(
            self,
            *_args,
            prompt_tokens = None,
            **_kwargs,
        ):
            return prompt_tokens

    sent = _capture_upstream(monkeypatch)
    # A server that parks slots admits without the KV budget.
    monkeypatch.setenv("UNSLOTH_LLAMA_ADMISSION_KV_BUDGET", "0")
    body = _part_body("data:video/mp4;base64," + "A" * 40_000, **extra)
    if "grammar" not in extra:
        body["tools"] = [_CLIENT_TOOL]
    with _client(monkeypatch, _ThinkingGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 200, response.text
    assert sent[0].get("thinking_budget_tokens") == budget
    assert len(counted) == priced


@pytest.mark.parametrize("policy", ["truncate_oldest", "truncate_middle"])
@pytest.mark.parametrize("price", [{"studio_video_tokens": 500}, {}])
def test_overflow_trimming_does_not_charge_a_clip_by_its_length(policy, price):
    def _trim(clip):
        part = {"type": "input_video", "input_video": {"data": clip}, **price}
        messages = []
        for i in range(6):
            messages += [
                {"role": "user", "content": f"question {i} " + "word " * 500},
                {"role": "assistant", "content": f"answer {i} " + "word " * 500},
            ]
        body = {"messages": [*messages, {"role": "user", "content": [part]}]}
        error = "request (9000 tokens) exceeds the available context size (8192 tokens)"
        assert inference_route._apply_overflow_truncation(body, error, policy)
        assert body["messages"][-1]["content"] == [part]
        return [m["content"] for m in body["messages"][:-1]]

    kept = _trim("A" * 1_000_000)
    assert kept == _trim("A" * 8)
    assert any("question" in text for text in kept[1:])


@pytest.mark.parametrize(
    "backend, clip, status, words",
    [
        (lambda: _ToolGguf(has_video = False), _DATA_URI, 400, "cannot take video input"),
        (lambda: _ToolGguf(has_video = False, needs_ffmpeg = True), _DATA_URI, 400, "ffmpeg"),
        (_ToolGguf, _REMOTE, 400, ""),
        (_ToolGguf, "file:///etc/passwd", 400, "Unsupported video URL scheme"),
    ],
)
def test_the_tool_path_refuses_a_clip_as_the_plain_path_does(
    monkeypatch, backend, clip, status, words
):
    sent = _capture_upstream(monkeypatch)
    with _client(monkeypatch, backend()) as client:
        plain = client.post("/v1/chat/completions", json = _part_body(clip))
        tools = client.post("/v1/chat/completions", json = _part_body(clip, tools = [_CLIENT_TOOL]))
    assert tools.status_code == plain.status_code == status
    assert _detail(tools) == _detail(plain)
    assert words in _detail(tools)
    assert sent == []


def test_the_tool_path_refuses_clips_over_the_forward_budget(monkeypatch):
    sent = _capture_upstream(monkeypatch)
    monkeypatch.setattr(inference_route, "_LLAMA_VIDEO_FORWARD_B64_CHARS", 8)
    with _client(monkeypatch, _ToolGguf()) as client:
        response = client.post(
            "/v1/chat/completions", json = _part_body(_DATA_URI, tools = [_CLIENT_TOOL])
        )
    assert response.status_code == 413
    assert sent == []


def test_a_durable_chat_run_refuses_a_clip_in_either_spelling():
    """The request payload persists verbatim, so a data URI would sit in request_json for the
    life of the thread. The gate is field-shaped, so the part needs its own predicate."""
    from fastapi import HTTPException
    from routes.chat_generation_runs import CreateChatGenerationRun, _sanitize_request

    for body in (_part_body(_DATA_URI), _field_body()):
        run = CreateChatGenerationRun(
            runId = "run-1",
            threadId = "thread-1",
            userMessageId = "user-1",
            assistantMessageId = "assistant-1",
            requestPayload = {k: v for k, v in body.items() if k != "stream"},
        )
        with pytest.raises(HTTPException) as exc:
            _sanitize_request(run)
        assert exc.value.status_code == 400
        assert "Media chat runs" in str(exc.value.detail)


def test_a_durable_chat_run_still_takes_a_plain_text_turn():
    """The control: the media gate must not start refusing ordinary durable runs."""
    from routes.chat_generation_runs import CreateChatGenerationRun, _sanitize_request

    run = CreateChatGenerationRun(
        runId = "run-1",
        threadId = "thread-1",
        userMessageId = "user-1",
        assistantMessageId = "assistant-1",
        requestPayload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert _sanitize_request(run) is not None


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_a_clip_on_a_non_user_turn_is_refused(monkeypatch, role):
    """Media belongs on user turns only, else llama-server output is template-dependent."""
    body = {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [
            {"role": role, "content": [{"type": "video_url", "video_url": {"url": _DATA_URI}}]},
            {"role": "user", "content": "go"},
        ],
    }
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 422


def test_a_clip_on_a_user_turn_is_accepted(monkeypatch):
    """The control: the role rule must not refuse the placement it exists to protect."""
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body(_DATA_URI))
    assert response.status_code == 200


def test_admission_charges_each_clip_once_and_not_as_prompt_text():
    """Pricing a megabytes-long data URI as prompt text would swamp the estimate."""
    from models.inference import ChatCompletionRequest

    big = "data:video/mp4;base64," + "A" * 40_000
    one = ChatCompletionRequest.model_validate(_part_body(big))
    two = ChatCompletionRequest.model_validate(_part_body(big, big))
    charge_one = inference_route._openai_llama_admission_media_tokens(one)
    charge_two = inference_route._openai_llama_admission_media_tokens(two)
    assert charge_two - charge_one == pytest.approx(charge_one, rel = 0.05)

    estimate, _ = inference_route._openai_llama_admission_messages_for_estimate(
        [m.model_dump(exclude_none = True) for m in one.messages]
    )
    assert "A" * 40_000 not in str(estimate)


def test_admission_prices_the_two_spellings_of_one_clip_alike():
    from models.inference import ChatCompletionRequest

    clip = "data:video/mp4;base64," + "A" * 40_000
    part = ChatCompletionRequest.model_validate(_part_body(clip))
    field = ChatCompletionRequest.model_validate(_field_body(clip))
    assert inference_route._openai_llama_admission_media_tokens(
        part
    ) == inference_route._openai_llama_admission_media_tokens(field)


def test_the_rolling_context_does_not_price_a_clip_as_text():
    """Trimming counts turns to pick drops; a clip priced as text would evict its neighbors."""
    from core.inference.context_window import _UNPRICED_MEDIA_TYPES
    assert {"video_url", "input_video"} <= set(_UNPRICED_MEDIA_TYPES)


def test_an_unknown_part_type_is_still_refused_by_name(monkeypatch):
    """Registering video_url must not widen the catch-all; unknown types must still be refused."""
    body = {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [
            {"role": "user", "content": [{"type": "hologram_url", "hologram_url": {"url": "x"}}]}
        ],
    }
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = body)
    assert response.status_code == 400
    assert "hologram_url" in _detail(response)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/clip.mp4",
        "http://example.com/clip.mp4",
        "HTTPS://EXAMPLE.COM/Clip.MP4",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/clip.mp4",
        "http://[::1",
        "https://clips.example:bad/clip.mp4",
    ],
)
def test_a_remote_video_url_is_refused(monkeypatch, url):
    """Remote URLs are refused: llama-server follows redirects, which defeats host checks."""
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body(url))
    assert response.status_code == 400
    assert "Remote video URLs are not supported" in _detail(response)


def test_no_url_ever_reaches_llama_server_as_a_video(monkeypatch):
    """The refusal is the point: input_video must always carry bytes, never something to dial."""
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        client.post("/v1/chat/completions", json = _part_body(_DATA_URI))
    assert all("data" in part["input_video"] for part in _sent_media(backend))
    assert not any("url" in part["input_video"] for part in _sent_media(backend))


def test_the_dispatch_boundary_refuses_a_remote_url_on_its_own():
    """The pre-switch check does not run here, so translation must refuse remote URLs too."""
    from fastapi import HTTPException

    messages = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": _REMOTE}}]}]
    with pytest.raises(HTTPException) as exc:
        inference_route._translate_video_parts(messages)
    assert exc.value.status_code == 400
    assert "Remote video URLs are not supported" in exc.value.detail


def test_both_spellings_refuse_a_remote_clip_alike(monkeypatch):
    with _client(monkeypatch, _VideoGguf()) as client:
        part = client.post("/v1/chat/completions", json = _part_body(_REMOTE))
        field = client.post("/v1/chat/completions", json = _field_body(_REMOTE))
    assert part.status_code == field.status_code == 400
    assert _detail(part) == _detail(field)


def _older_turn_body(clip = _DATA_URI):
    return {
        "model": "test/model.gguf",
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": clip}},
                    {"type": "text", "text": "what is this?"},
                ],
            },
            {"role": "assistant", "content": "a clip"},
            {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
        ],
    }


def test_a_clip_on_an_older_turn_is_refused_on_a_non_gguf_backend():
    """GGUF keeps a clip on its turn; non-GGUF and MLX do not, so refuse it to stop divergence."""
    from fastapi import HTTPException
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest.model_validate(_older_turn_body())
    with pytest.raises(HTTPException) as exc:
        inference_route._local_video_clips(payload, {"is_vision": True, "has_video_input": True})
    assert exc.value.status_code == 400
    assert "attached to the latest message" in exc.value.detail


def test_a_clip_on_the_latest_turn_is_still_served_on_a_non_gguf_backend():
    from models.inference import ChatCompletionRequest
    payload = ChatCompletionRequest.model_validate(_part_body(_DATA_URI))
    assert inference_route._local_video_clips(
        payload, {"is_vision": True, "has_video_input": True}
    ) == [_CLIP_B64]


def test_the_legacy_field_is_not_treated_as_an_older_turn():
    """video_base64 has no turn to belong to, so it is always the newest attachment."""
    from models.inference import ChatCompletionRequest

    payload = ChatCompletionRequest.model_validate(_field_body())
    assert inference_route._video_is_on_an_older_turn(payload) is False
    assert inference_route._local_video_clips(
        payload, {"is_vision": True, "has_video_input": True}
    ) == [_CLIP_B64]


def test_gguf_still_keeps_a_clip_on_the_turn_that_carried_it(monkeypatch):
    """The refusal above is a non-GGUF limit, not a new rule for everyone."""
    backend = _VideoGguf()
    with _client(monkeypatch, backend) as client:
        response = client.post("/v1/chat/completions", json = _older_turn_body())
    assert response.status_code == 200
    turns = [
        m
        for m in backend.dispatched[0]["messages"]
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]
    assert [p.get("type") for p in turns[0]["content"]] == ["input_video", "text"]
    assert [p.get("type") for p in turns[-1]["content"]] == ["text"]


def test_validation_does_not_copy_the_clip():
    """Validation runs twice per request; header slicing copied the whole 89 MB clip each time."""
    import tracemalloc

    from models.inference import ChatCompletionRequest

    clip = "data:video/mp4;base64," + "A" * (8 * 1024 * 1024)
    payload = ChatCompletionRequest.model_validate(_part_body(clip))
    tracemalloc.start()
    try:
        assert inference_route._request_video_rejection(payload) is None
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024, f"validation allocated {peak} bytes for an 8 MB clip"


@pytest.mark.parametrize(
    "clip, expected",
    [
        ("data:video/mp4;base64," + "A" * 40, None),
        ("A" * 40, None),
        ("", (400, "Could not read the provided video file.")),
        ("data:video/mp4;base64,", (400, "Could not read the provided video file.")),
        ("data:video/mp4;base64", (400, "Could not read the provided video file.")),
    ],
)
def test_the_measured_verdict_matches_the_sliced_one(clip, expected):
    """The fast path has to agree with _video_b64_rejection, header handling included."""
    assert inference_route._video_size_rejection(clip) == expected
    assert inference_route._video_b64_rejection(clip)[1] == expected


def test_the_measured_verdict_agrees_on_the_cap_boundary():
    limit = inference_route._MAX_VIDEO_B64_CHARS
    for length in (limit, limit + 1):
        clip = "data:video/mp4;base64," + "A" * length
        assert (
            inference_route._video_size_rejection(clip)
            == (inference_route._video_b64_rejection(clip)[1])
        )


def test_a_part_carried_clip_is_transcoded_like_the_legacy_field(monkeypatch):
    """Only the legacy field is shrunk; parts need it too, else resolution depends on spelling."""
    seen = []

    def _shrink(
        clip,
        cap,
        *,
        sampled_fps = None,
        ffmpeg_dir = None,
        env = None,
    ):
        seen.append(clip)
        return "SHRUNK"

    monkeypatch.setattr(inference_route, "shrink_video_for_llama", _shrink)

    part_backend = _VideoGguf()
    with _client(monkeypatch, part_backend) as client:
        assert client.post("/v1/chat/completions", json = _part_body(_DATA_URI)).status_code == 200
    field_backend = _VideoGguf()
    with _client(monkeypatch, field_backend) as client:
        assert client.post("/v1/chat/completions", json = _field_body()).status_code == 200

    assert seen == [_CLIP_B64, _CLIP_B64], "both spellings must reach the transcoder"
    assert _sent_media(part_backend) == _sent_media(field_backend)
    assert _sent_media(part_backend) == [{"type": "input_video", "input_video": {"data": "SHRUNK"}}]


def test_several_clips_are_capped_in_aggregate_not_only_per_clip():
    """Every clip is transcoded and shrink_video_for_llama allows 300s each, so N clips just
    under the per-clip limit is N*300s of ffmpeg for one request."""
    from models.inference import ChatCompletionRequest

    half = "data:video/mp4;base64," + "A" * (inference_route._MAX_VIDEO_B64_CHARS // 2 + 10)
    one = ChatCompletionRequest.model_validate(_part_body(half))
    assert inference_route._request_video_rejection(one) is None
    two = ChatCompletionRequest.model_validate(_part_body(half, half))
    rejection = inference_route._request_video_rejection(two)
    assert rejection is not None and rejection[0] == 413
    assert "per request" in rejection[1]


def test_the_aggregate_cap_counts_the_legacy_field_too():
    """Otherwise the field plus a part could exceed it together."""
    from models.inference import ChatCompletionRequest

    half = "data:video/mp4;base64," + "A" * (inference_route._MAX_VIDEO_B64_CHARS // 2 + 10)
    body = _part_body(half)
    body["video_base64"] = half
    rejection = inference_route._request_video_rejection(ChatCompletionRequest.model_validate(body))
    assert rejection is not None and rejection[0] == 413


def test_recosting_drops_a_clip_the_conversation_has_evicted():
    """truncate_oldest may evict clips; recosting must drop them or later rounds over-reserve."""
    from models.inference import ChatCompletionRequest

    clip = "data:video/mp4;base64," + "A" * 40_000
    payload = ChatCompletionRequest.model_validate(_part_body(clip))
    opening = inference_route._openai_llama_admission_media_tokens(payload)
    assert opening > 1000

    evicted = inference_route._openai_llama_admission_media_tokens(
        payload, message_video_clips = inference_route._conversation_video_clips([])
    )
    assert evicted == 0


def test_recosting_still_charges_a_clip_the_conversation_kept():
    """Reading video_url alone would find nothing post-translation and charge no video at all."""
    from models.inference import ChatCompletionRequest

    clip = "A" * 40_000
    payload = ChatCompletionRequest.model_validate(_part_body("data:video/mp4;base64," + clip))
    conversation = [
        {"role": "user", "content": [{"type": "input_video", "input_video": {"data": clip}}]}
    ]
    kept = inference_route._openai_llama_admission_media_tokens(
        payload, message_video_clips = inference_route._conversation_video_clips(conversation)
    )
    assert kept == len(clip) // 4


@pytest.mark.parametrize("body", [_part_body, _field_body])
@pytest.mark.parametrize(("server_count", "charged"), [(1481, 1481), (None, 10_000)])
def test_a_clip_reserves_the_tokens_the_server_counts_for_it(
    monkeypatch, body, server_count, charged
):
    from models.inference import ChatCompletionRequest

    clip = "A" * 40_000
    request = body(f"data:video/mp4;base64,{clip}")
    backend = _VideoGguf()
    monkeypatch.setattr(
        backend, "video_tokens", lambda data: server_count if data == clip else 0, raising = False
    )
    assert _client(monkeypatch, backend).post("/v1/chat/completions", json = request).is_success

    sent = backend.dispatched[0]["messages"]
    reserved = inference_route._openai_llama_admission_media_tokens(
        ChatCompletionRequest.model_validate(request),
        message_video_clips = inference_route._conversation_video_clips(sent),
        fitted_messages = sent,
    )
    assert reserved == charged


def test_a_clip_is_not_counted_when_admission_goes_by_slots(monkeypatch):
    backend = _VideoGguf()
    counted = []
    monkeypatch.setattr(backend, "video_tokens", counted.append, raising = False)
    monkeypatch.setattr(
        inference_route, "_openai_llama_admission_server_parks", lambda _backend: True
    )
    request = _part_body("data:video/mp4;base64," + "A" * 40)
    assert _client(monkeypatch, backend).post("/v1/chat/completions", json = request).is_success
    assert len(backend.dispatched) == 1 and not counted


def test_the_legacy_field_is_not_charged_twice_during_recosting():
    """_inject_video_part splices in the legacy clip; the field too would charge it twice."""
    from models.inference import ChatCompletionRequest

    clip = "A" * 40_000
    payload = ChatCompletionRequest.model_validate(
        _field_body("data:video/mp4;base64," + clip, text = "hi")
    )
    conversation = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    inference_route._inject_video_part(conversation, clip)

    opening = inference_route._openai_llama_admission_media_tokens(payload)
    recost = inference_route._openai_llama_admission_media_tokens(
        payload,
        message_video_clips = inference_route._conversation_video_clips(conversation),
    )
    assert recost == pytest.approx(opening, rel = 0.01)


def test_audio_is_still_charged_from_the_field_during_recosting():
    """Only video is spliced into the conversation; dropping audio with it would undercharge."""
    from models.inference import ChatCompletionRequest

    body = _field_body("data:video/mp4;base64," + "A" * 400)
    body["audio_base64"] = "B" * 4000
    payload = ChatCompletionRequest.model_validate(body)
    assert (
        inference_route._openai_llama_admission_media_tokens(payload, message_video_clips = [])
        == 1000
    )


def test_many_tiny_clips_are_refused_by_count_not_only_by_bytes():
    """Each clip is its own ffprobe and ffmpeg (30s and 300s ceilings), so thousands of tiny
    clips stay under the byte cap while holding the request and its lease for hours."""
    from models.inference import ChatCompletionRequest

    tiny = "data:video/mp4;base64,QUJD"
    many = ChatCompletionRequest.model_validate(
        _part_body(*[tiny] * (inference_route._MAX_VIDEO_CLIPS_PER_REQUEST + 1))
    )
    rejection = inference_route._request_video_rejection(many)
    assert rejection is not None and rejection[0] == 400
    assert "Too many videos" in rejection[1]


def test_a_request_at_the_clip_limit_is_still_served():
    """The count cap must bound abuse, not ordinary multi-clip use."""
    from models.inference import ChatCompletionRequest

    tiny = "data:video/mp4;base64,QUJD"
    ok = ChatCompletionRequest.model_validate(
        _part_body(*[tiny] * inference_route._MAX_VIDEO_CLIPS_PER_REQUEST)
    )
    assert inference_route._request_video_rejection(ok) is None


def test_the_clip_count_includes_the_legacy_field():
    """Otherwise the field plus the maximum parts exceeds the bound together."""
    from models.inference import ChatCompletionRequest

    tiny = "data:video/mp4;base64,QUJD"
    body = _part_body(*[tiny] * inference_route._MAX_VIDEO_CLIPS_PER_REQUEST)
    body["video_base64"] = tiny
    rejection = inference_route._request_video_rejection(ChatCompletionRequest.model_validate(body))
    assert rejection is not None and rejection[0] == 400


def test_a_clip_still_over_the_forward_budget_after_transcoding_is_refused(monkeypatch):
    """shrink_video_for_llama returns the original on failure; past 100 MB llama-server 413s it blind."""
    limit = inference_route._LLAMA_VIDEO_FORWARD_B64_CHARS
    returned = {}
    monkeypatch.setattr(
        inference_route, "shrink_video_for_llama", lambda clip, cap, **_: returned["clip"]
    )
    failed = []
    monkeypatch.setattr(
        inference_route.api_monitor, "fail", lambda mid, detail: failed.append(detail)
    )

    returned["clip"] = "A" * limit
    with _client(monkeypatch, _VideoGguf()) as client:
        assert client.post("/v1/chat/completions", json = _part_body(_DATA_URI)).status_code == 200

    returned["clip"] = "A" * (limit + 1)
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body(_DATA_URI))
    assert response.status_code == 413
    assert "Trim it" in response.json()["detail"]
    assert any("Trim it" in d for d in failed), "the monitor entry must be finalized"


def test_the_forward_budget_covers_every_clip_in_the_request_together(monkeypatch):
    half = "A" * (inference_route._LLAMA_VIDEO_FORWARD_B64_CHARS // 2 + 4)
    monkeypatch.setattr(inference_route, "shrink_video_for_llama", lambda clip, cap, **_: half)

    with _client(monkeypatch, _VideoGguf()) as client:
        assert client.post("/v1/chat/completions", json = _part_body(_DATA_URI)).status_code == 200
    with _client(monkeypatch, _VideoGguf()) as client:
        response = client.post("/v1/chat/completions", json = _part_body(_DATA_URI, _DATA_URI))
    assert response.status_code == 413
    assert "Trim it" in response.json()["detail"]
