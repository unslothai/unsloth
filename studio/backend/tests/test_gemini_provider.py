# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemini native translation: outbound body shape and inbound SSE chunks, via httpx.MockTransport."""

import asyncio
import base64
import io
import json
import threading

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient


_active_mock_clients: list[httpx.AsyncClient] = []


def _assistant_call(
    name,
    arguments,
    *,
    id = "call_1",
    content = "",
):
    """An assistant turn whose only content is one function tool call."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def _drive(coro):
    # Fresh loop per drive; close clients and asyncgens in it to avoid py3.13 'aclose never awaited'.
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(coro)
        while _active_mock_clients:
            mc = _active_mock_clients.pop()
            loop.run_until_complete(mc.aclose())
        return result
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()


_GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"


def _make_gemini_client(base_url: str = _GEMINI_API) -> ExternalProviderClient:
    return ExternalProviderClient(
        provider_type = "gemini",
        base_url = base_url,
        api_key = "AIza-test-key",
    )


def _mock_http(monkeypatch, handler):
    mock_client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(ep_mod, "_http_client", mock_client)
    _active_mock_clients.append(mock_client)


def _gemini_sse(events: list[dict]) -> bytes:
    """Encode a list of dicts as Gemini-style SSE frames (`data:` lines)."""
    chunks: list[str] = []
    for event in events:
        chunks.append(f"data: {json.dumps(event)}")
        chunks.append("")
    return ("\n".join(chunks) + "\n").encode("utf-8")


def _tool(*, name = "f", **fields):
    """One function tool; ``fields`` fill out the body beside its name."""
    return {"type": "function", "function": {"name": name, **fields}}


def _tools(*, name = "f", **fields):
    """A one-tool catalog in the OpenAI wire shape."""
    return [_tool(name = name, **fields)]


def _function_declarations(captured):
    """The functionDeclarations Gemini was sent, or None when the request carried no tools."""
    tools = captured["body"].get("tools") or []
    return next((t["functionDeclarations"] for t in tools if "functionDeclarations" in t), None)


def _capture_responses_input(monkeypatch, messages):
    """Drive one OpenAI Responses stream and return the ``input`` items it put on the wire."""
    captured: dict = {"input_items": None}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured["input_items"] = body.get("input")
        return httpx.Response(
            200,
            content = b'data: {"type":"response.completed","response":{"output":[],"usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openai",
            base_url = "https://api.openai.com/v1",
            api_key = "sk-test",
        )
        async for _ in client.stream_chat_completion(
            messages = messages, model = "gpt-5.5", temperature = 0.7, top_p = 1.0, max_tokens = 16
        ):
            pass
        await client.close()

    _drive(run())
    return captured["input_items"] or []


def _event(
    parts,
    *,
    finish_reason: str | None = "STOP",
    usage = None,
    **candidate,
):
    """One Gemini SSE event: a model turn carrying ``parts``, plus optional usage metadata."""
    event = {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                **candidate,
                "finishReason": finish_reason,
            }
        ]
    }
    if usage is not None:
        event["usageMetadata"] = usage
    return event


def _capture_body(monkeypatch, **kwargs) -> dict:
    """Drive a single stream and return the captured outbound request body."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        captured["headers"] = dict(request.headers)
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(
            200,
            content = _gemini_sse(
                [_event([{"text": "ok"}], usage = {"promptTokenCount": 1, "candidatesTokenCount": 1})]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    messages = kwargs.pop("messages", [{"role": "user", "content": "hi"}])
    model = kwargs.pop("model", "gemini-2.5-flash")
    temperature = kwargs.pop("temperature", 0.7)
    top_p = kwargs.pop("top_p", 0.95)
    max_tokens = kwargs.pop("max_tokens", 64)
    client_kwargs = {"base_url": kwargs.pop("base_url")} if "base_url" in kwargs else {}

    async def run():
        client = _make_gemini_client(**client_kwargs)
        async for _ in client.stream_chat_completion(
            messages = messages,
            model = model,
            temperature = temperature,
            top_p = top_p,
            max_tokens = max_tokens,
            **kwargs,
        ):
            pass
        await client.close()

    _drive(run())
    return captured


def _collect(monkeypatch, sse_events, **kwargs) -> list[str]:
    """Drive a stream with a custom set of SSE events and return raw lines."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = _gemini_sse(sse_events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    messages = kwargs.pop("messages", [{"role": "user", "content": "hi"}])
    model = kwargs.pop("model", "gemini-2.5-flash")
    temperature = kwargs.pop("temperature", 0.7)
    top_p = kwargs.pop("top_p", 0.95)
    max_tokens = kwargs.pop("max_tokens", 64)

    out: list[str] = []

    async def run():
        client = _make_gemini_client()
        async for line in client.stream_chat_completion(
            messages = messages,
            model = model,
            temperature = temperature,
            top_p = top_p,
            max_tokens = max_tokens,
            **kwargs,
        ):
            out.append(line)
        await client.close()

    _drive(run())
    return out


def _parse_chunks(lines: list[str]) -> list[dict]:
    out: list[dict] = []
    for raw in lines:
        if not raw.startswith("data:"):
            continue
        payload = raw[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            out.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return out


def test_request_body_uses_contents_and_parts_shape(monkeypatch):
    """OpenAI messages must be translated to Gemini's `contents` shape."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "Follow up"},
        ],
    )
    body = captured["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}, body
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Hello"}]},
        {"role": "model", "parts": [{"text": "Hi there"}]},
        {"role": "user", "parts": [{"text": "Follow up"}]},
    ], body["contents"]
    gc = body["generationConfig"]
    assert gc["temperature"] == 0.7
    assert gc["topP"] == 0.95
    assert gc["maxOutputTokens"] == 64


def test_request_url_targets_stream_generate_content(monkeypatch):
    """Helper must POST to /v1beta/models/{model}:streamGenerateContent?alt=sse."""
    captured = _capture_body(monkeypatch, model = "gemini-2.5-pro")
    url = captured["url"]
    assert ":streamGenerateContent" in url, url
    assert "alt=sse" in url, url
    assert "/v1beta/models/gemini-2.5-pro" in url, url
    assert captured["method"] == "POST"


def test_request_auth_header_uses_x_goog_api_key(monkeypatch):
    """API key must be sent on `x-goog-api-key`, not Authorization."""
    captured = _capture_body(monkeypatch)
    hdrs = captured["headers"]
    assert hdrs.get("x-goog-api-key") == "AIza-test-key", hdrs
    assert "authorization" not in {k.lower() for k in hdrs}, hdrs


def test_top_k_forwarded_only_when_positive(monkeypatch):
    """top_k is opt-in; only positive integers reach the wire."""
    captured = _capture_body(monkeypatch, top_k = 40)
    assert captured["body"]["generationConfig"]["topK"] == 40

    captured = _capture_body(monkeypatch, top_k = 0)
    assert "topK" not in captured["body"]["generationConfig"]


def test_presence_penalty_forwarded_to_generation_config(monkeypatch):
    """A non-zero presence_penalty reaches generationConfig.presencePenalty."""
    captured = _capture_body(monkeypatch, presence_penalty = 0.7)
    assert captured["body"]["generationConfig"]["presencePenalty"] == 0.7

    # Zero is omitted, matching top_k.
    captured = _capture_body(monkeypatch, presence_penalty = 0.0)
    assert "presencePenalty" not in captured["body"]["generationConfig"]


def test_gemini25_flash_thinking_disabled_sets_budget_zero(monkeypatch):
    """Gemini 2.5 Flash still uses thinkingBudget; 0 = off."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash",
        enable_thinking = False,
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc == {"thinkingBudget": 0}, tc


def test_gemini3_flash_thinking_disabled_uses_minimal_level(monkeypatch):
    """Gemini 3 Flash uses thinkingLevel; "off" maps to minimal
    (Gemini 3 cannot turn thinking fully off)."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.5-flash",
        enable_thinking = False,
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc == {"thinkingLevel": "minimal"}, tc


def test_gemini25_pro_thinking_disabled_uses_small_budget(monkeypatch):
    """Gemini 2.5 Pro 400s on thinkingBudget=0 ("only works in thinking
    mode"); coerce to a small positive budget."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-pro",
        enable_thinking = False,
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc is not None and tc.get("thinkingBudget", 0) > 0, tc


def test_gemini3_pro_thinking_disabled_uses_low_level(monkeypatch):
    """Gemini 3 Pro's thinkingLevel rejects 'minimal', so 'off' coerces to 'low'."""
    for model in (
        "gemini-3.1-pro-preview",
        "gemini-3-pro-preview",
        "gemini-3.5-pro",
        "gemini-pro-latest",
    ):
        captured = _capture_body(
            monkeypatch,
            model = model,
            enable_thinking = False,
        )
        tc = captured["body"]["generationConfig"].get("thinkingConfig")
        assert tc == {"thinkingLevel": "low"}, (model, tc)


def test_gemini25_flash_effort_levels_map_to_budgets(monkeypatch):
    """Gemini 2.5 Flash retains the integer thinkingBudget ladder."""
    cases = {
        "minimal": 512,
        "low": 2048,
        "medium": 8192,
        "high": 24576,
        "max": -1,
        "xhigh": -1,
    }
    for effort, expected in cases.items():
        captured = _capture_body(
            monkeypatch,
            model = "gemini-2.5-flash",
            reasoning_effort = effort,
        )
        tc = captured["body"]["generationConfig"].get("thinkingConfig")
        assert tc == {"thinkingBudget": expected, "includeThoughts": True}, (effort, tc)


def test_gemini3_flash_effort_levels_map_to_thinking_level(monkeypatch):
    cases = {
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "max": "high",
    }
    for effort, expected in cases.items():
        captured = _capture_body(
            monkeypatch,
            model = "gemini-3.5-flash",
            reasoning_effort = effort,
        )
        tc = captured["body"]["generationConfig"].get("thinkingConfig")
        assert tc == {"thinkingLevel": expected, "includeThoughts": True}, (effort, tc)


def test_gemini3_pro_passes_medium_through(monkeypatch):
    """https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-1-pro"""
    for model in (
        "gemini-3.1-pro-preview",
        "gemini-pro-latest",
    ):
        captured = _capture_body(
            monkeypatch,
            model = model,
            reasoning_effort = "medium",
        )
        tc = captured["body"]["generationConfig"].get("thinkingConfig")
        assert tc == {"thinkingLevel": "medium", "includeThoughts": True}, (model, tc)


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-4-pro",
        "gemini-4.1-flash",
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"reasoning_effort": "minimal"},
        {"reasoning_effort": "none"},
        {"enable_thinking": False},
    ],
)
def test_new_gemini_thinking_floor(monkeypatch, model, kwargs):
    body = _capture_body(monkeypatch, model = model, **kwargs)["body"]
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-4-pro",
        "gemini-4.1-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ],
)
def test_new_gemini_rejects_presence_penalty(monkeypatch, model):
    body = _capture_body(monkeypatch, model = model, presence_penalty = 0.5)["body"]
    assert "presencePenalty" not in body["generationConfig"]


def test_gemini_35_flash_still_forwards_presence_penalty(monkeypatch):
    body = _capture_body(monkeypatch, model = "gemini-3.5-flash", presence_penalty = 0.5)["body"]
    assert body["generationConfig"]["presencePenalty"] == 0.5


def _drive_with_first_status(monkeypatch, model, first_error, **kwargs):
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode("utf-8")))
        if len(bodies) == 1:
            return httpx.Response(400, json = {"error": {"code": 400, "message": first_error}})
        return httpx.Response(
            200,
            content = _gemini_sse([_event([{"text": "ok"}])]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)
    lines: list[str] = []

    async def run():
        client = _make_gemini_client()
        async for line in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}], model = model, **kwargs
        ):
            lines.append(line)
        await client.close()

    _drive(run())
    return bodies, "\n".join(lines)


def test_gemini_retries_without_refused_presence_penalty(monkeypatch):
    monkeypatch.setattr(ep_mod, "_gemini_penalty_refused", set())
    bodies, out = _drive_with_first_status(
        monkeypatch,
        "gemini-3.1-pro-preview",
        "Penalty is not enabled for this model",
        presence_penalty = 0.5,
        temperature = 0.7,
    )
    assert bodies[0]["generationConfig"]["presencePenalty"] == 0.5
    assert len(bodies) == 2
    assert "presencePenalty" not in bodies[1]["generationConfig"]
    assert bodies[1]["generationConfig"]["temperature"] == 0.7
    assert '"ok"' in out and "Penalty" not in out
    assert "gemini-3.1-pro-preview" in ep_mod._gemini_penalty_refused
    later = _capture_body(monkeypatch, model = "gemini-3.1-pro-preview", presence_penalty = 0.5)
    assert "presencePenalty" not in later["body"]["generationConfig"]


def test_gemini_other_400_is_not_retried(monkeypatch):
    monkeypatch.setattr(ep_mod, "_gemini_penalty_refused", set())
    bodies, out = _drive_with_first_status(
        monkeypatch, "gemini-3.5-flash", "API key not valid", presence_penalty = 0.5
    )
    assert len(bodies) == 1
    assert "API key not valid" in out
    assert not ep_mod._gemini_penalty_refused


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ],
)
def test_gemini_no_penalty_models_keep_minimal_thinking(monkeypatch, model):
    body = _capture_body(monkeypatch, model = model, reasoning_effort = "minimal")["body"]
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "minimal"


@pytest.mark.parametrize("requested,expected", [(8192, 4096), (1024, 1024)])
def test_gemini_lite_image_output_limit(monkeypatch, requested, expected):
    body = _capture_body(monkeypatch, model = "gemini-3.1-flash-lite-image", max_tokens = requested)[
        "body"
    ]
    assert body["generationConfig"]["maxOutputTokens"] == expected


def test_gemini_nano_banana_search_grounding(monkeypatch):
    body = _capture_body(
        monkeypatch,
        model = "gemini-nano-banana-2.1",
        enabled_tools = ["web_search", "image_generation"],
    )["body"]
    assert {"googleSearch": {}} in body.get("tools", [])


def test_gemini3_pro_minimal_effort_coerces_to_low(monkeypatch):
    """Gemini 3 Pro rejects thinkingLevel="minimal", so use "low"."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.1-pro-preview",
        reasoning_effort = "minimal",
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc == {"thinkingLevel": "low", "includeThoughts": True}, tc


def test_gemini3_flash_effort_none_maps_to_minimal(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.5-flash",
        reasoning_effort = "none",
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc == {"thinkingLevel": "minimal"}, tc


def test_thinking_default_omits_thinking_config(monkeypatch):
    """Google's server-side default applies when neither thinking knob is supplied."""
    captured = _capture_body(monkeypatch, model = "gemini-3.5-flash")
    gc = captured["body"]["generationConfig"]
    assert "thinkingConfig" not in gc, gc


@pytest.mark.parametrize(
    ("model", "kwargs"),
    (
        ("gemini-3.6-flash", {"reasoning_effort": "high"}),
        ("gemini-3.1-pro-preview", {"reasoning_effort": "low"}),
        ("gemini-2.5-flash", {"reasoning_effort": "medium"}),
        ("gemma-4-31b-it", {"enable_thinking": True}),
    ),
)
def test_thinking_on_asks_gemini_for_its_thoughts(monkeypatch, model, kwargs):
    tc = _capture_body(monkeypatch, model = model, **kwargs)["body"]["generationConfig"][
        "thinkingConfig"
    ]
    assert tc.get("includeThoughts") is True, (model, tc)


@pytest.mark.parametrize(
    ("model", "kwargs"),
    (
        ("gemini-3.6-flash", {"reasoning_effort": "none"}),
        ("gemini-2.5-flash", {"enable_thinking": False}),
        ("gemini-2.5-pro", {"enable_thinking": False}),
        ("gemma-4-31b-it", {"enable_thinking": False}),
    ),
)
def test_thinking_off_does_not_ask_for_thoughts(monkeypatch, model, kwargs):
    tc = _capture_body(monkeypatch, model = model, **kwargs)["body"]["generationConfig"][
        "thinkingConfig"
    ]
    assert "includeThoughts" not in tc, (model, tc)


def test_thought_parts_stream_as_reasoning_not_answer(monkeypatch):
    sse = [
        _event(
            [{"text": "Unsigned preface. ", "thought": True}],
            finish_reason = None,
        ),
        _event(
            [
                {
                    "text": "**Reading the riddle**",
                    "thought": True,
                    "thoughtSignature": "SIG-THOUGHT",
                }
            ],
            finish_reason = None,
        ),
        _event([{"text": "The man is your son."}], finish_reason = None),
        _event([{"text": "", "thoughtSignature": "SIG"}]),
    ]
    chunks = _parse_chunks(
        _collect(monkeypatch, sse, model = "gemini-3.6-flash", reasoning_effort = "high")
    )
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    answer = "".join(d.get("content") or "" for d in deltas)
    assert reasoning == "Unsigned preface. **Reading the riddle**", deltas
    assert answer == "The man is your son.", deltas
    thought_extras = [
        delta["extra_content"]["google"]["thought_part"]
        for delta in deltas
        if delta.get("reasoning_content")
    ]
    assert thought_extras == [
        {"text": "Unsigned preface. "},
        {"text": "**Reading the riddle**", "thought_signature": "SIG-THOUGHT"},
    ]


def test_nano_banana_alias_routes_through_image_modalities(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        model = "nano-banana-pro-preview",
        enabled_tools = ["image_generation"],
    )
    gc = captured["body"]["generationConfig"]
    assert gc.get("responseModalities") == ["TEXT", "IMAGE"], gc


def test_image_capable_model_without_image_pill_stays_text_only(monkeypatch):
    """Forcing TEXT avoids billed images because Google image models default to text and image."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = [],
    )
    gc = captured["body"]["generationConfig"]
    assert gc.get("responseModalities") == ["TEXT"], gc


def test_image_models_skip_thinking_config(monkeypatch):
    """Image-tier ids have no visible thinking knob and must NOT forward
    thinkingConfig even when stale UI state still sends `reasoning_effort` or
    `enable_thinking=False`."""
    for model in (
        "gemini-2.5-flash-image",
        "gemini-3.1-flash-image-preview",
        "gemini-3-pro-image-preview",
        "nano-banana-pro-preview",
    ):
        captured = _capture_body(
            monkeypatch,
            model = model,
            reasoning_effort = "high",
            enable_thinking = False,
            enabled_tools = ["image_generation"],
        )
        gc = captured["body"]["generationConfig"]
        assert "thinkingConfig" not in gc, (model, gc)


def test_image_models_drop_code_execution(monkeypatch):
    """Image-tier model ids drop codeExecution silently; only Gemini 3 image models accept googleSearch."""
    for model in (
        "gemini-2.5-flash-image",
        "gemini-3.1-flash-image-preview",
        "gemini-3-pro-image-preview",
        "nano-banana-pro-preview",
    ):
        captured = _capture_body(
            monkeypatch,
            model = model,
            enabled_tools = ["image_generation", "code_execution"],
        )
        tools_arr = captured["body"].get("tools") or []
        names = [list(t.keys())[0] for t in tools_arr]
        assert "codeExecution" not in names, (model, tools_arr)


def test_gemini_35_pro_uses_thinking_level(monkeypatch):
    """`gemini-3.5-pro` is Gemini 3 family and uses thinkingLevel (not
    thinkingBudget). "Off" maps to "low" since Pro tier rejects "minimal"."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.5-pro",
        enable_thinking = False,
    )
    tc = captured["body"]["generationConfig"].get("thinkingConfig")
    assert tc == {"thinkingLevel": "low"}, tc


def test_gemini3_image_models_allow_google_search(monkeypatch):
    """Google documents Search grounding on the Gemini 3 image family
    (gemini-3-pro-image-preview, gemini-3.1-flash-image-preview,
    nano-banana-pro). codeExecution stays blocked on image mode."""
    for model in (
        "gemini-3-pro-image-preview",
        "gemini-3.1-flash-image-preview",
        "nano-banana-pro-preview",
    ):
        captured = _capture_body(
            monkeypatch,
            model = model,
            enabled_tools = ["image_generation", "web_search", "code_execution"],
        )
        tools_arr = captured["body"].get("tools") or []
        names = [list(t.keys())[0] for t in tools_arr]
        assert "googleSearch" in names, (model, tools_arr)
        assert "codeExecution" not in names, (model, tools_arr)


def test_legacy_image_models_block_google_search(monkeypatch):
    """Older Gemini image ids (gemini-2.5-flash-image) still 400 on
    `tools: [{googleSearch: {}}]`; backend keeps stripping it."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation", "web_search", "code_execution"],
    )
    assert "tools" not in captured["body"], captured["body"].get("tools")


def test_legacy_openai_base_url_normalized(monkeypatch):
    """Saved Gemini providers with the legacy `/v1beta/openai` base (from
    pre-PR OpenAI-compat plumbing) now point at the native endpoint without
    the user re-saving the connection."""
    client = ExternalProviderClient(
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key = "AIza-test-key",
    )
    assert client.base_url == "https://generativelanguage.googleapis.com/v1beta"


def test_finish_reason_swaps_to_tool_calls_when_function_call_emitted(monkeypatch):
    """Gemini emits finishReason="STOP" even for pure functionCall turns;
    surface as `tool_calls` so OAI clients run the tool."""
    sse = [_event([{"functionCall": {"name": "lookup", "args": {"k": "v"}}}])]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    finish_chunks = [
        c for c in chunks if c.get("choices", [{}])[0].get("finish_reason") is not None
    ]
    assert finish_chunks, chunks
    assert finish_chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", chunks


def test_thought_signature_round_trips_into_gemini_function_call(monkeypatch):
    """An assistant tool_call carrying `extra_content.google.thought_signature`
    must echo it back as a sibling of the Gemini functionCall part."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "lookup x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                        "extra_content": {"google": {"thought_signature": "SIG-ABC"}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "name": "lookup",
                "content": "{}",
            },
        ],
    )
    contents = captured["body"]["contents"]
    fc_turn = next((c for c in contents if c["role"] == "model"), None)
    assert fc_turn is not None, contents
    fc_part = next(
        (p for p in fc_turn["parts"] if "functionCall" in p),
        None,
    )
    assert fc_part is not None, fc_turn
    assert fc_part.get("thoughtSignature") == "SIG-ABC", fc_part


def _model_function_call_parts(captured) -> list[list[dict]]:
    return [
        [p for p in c["parts"] if "functionCall" in p]
        for c in captured["body"]["contents"]
        if c["role"] == "model"
    ]


def test_rag_autoinject_call_gets_the_dummy_thought_signature(monkeypatch):
    """The RAG auto-inject exchange is Studio's, not Gemini's; Gemini 3 400s on its unsigned functionCall."""
    from core.inference.tools import build_synthetic_search_exchange

    exchange = build_synthetic_search_exchange(
        tool_name = "search_knowledge_base",
        call_prefix = "rag_auto_",
        status_label = "Searching documents",
        query = "what does the file say",
        text = "passage",
        sources = [],
    )
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3-flash-preview",
        messages = [{"role": "user", "content": "what does the file say"}, *exchange["messages"]],
    )
    [[fc_part]] = _model_function_call_parts(captured)
    assert fc_part["functionCall"]["id"].startswith("rag_auto_"), fc_part
    assert fc_part["thoughtSignature"] == ep_mod._GEMINI_DUMMY_THOUGHT_SIGNATURE, fc_part


def test_dummy_thought_signature_only_fills_an_unsigned_step(monkeypatch):
    """Gemini signs only the first of parallel calls: a signed step is left as is, an unsigned one gets one dummy."""

    def _call(call_id, sig = None):
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
        if sig:
            call["extra_content"] = {"google": {"thought_signature": sig}}
        return call

    def _results(*ids):
        return [{"role": "tool", "tool_call_id": i, "name": "lookup", "content": "{}"} for i in ids]

    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "lookup"},
            {"role": "assistant", "content": "", "tool_calls": [_call("a", "SIG-A"), _call("b")]},
            *_results("a", "b"),
            {"role": "assistant", "content": "", "tool_calls": [_call("c"), _call("d")]},
            *_results("c", "d"),
        ],
    )
    signed, unsigned = _model_function_call_parts(captured)
    assert [p.get("thoughtSignature") for p in signed] == ["SIG-A", None], signed
    assert [p.get("thoughtSignature") for p in unsigned] == [
        ep_mod._GEMINI_DUMMY_THOUGHT_SIGNATURE,
        None,
    ], unsigned


def test_thought_signature_emitted_in_tool_call_delta(monkeypatch):
    """A Gemini functionCall part with `thoughtSignature` must surface it on
    the outbound OpenAI tool_calls delta via
    `extra_content.google.thought_signature`."""
    sse = [
        _event(
            [
                {
                    "functionCall": {"name": "lookup", "args": {"k": "v"}, "id": "call_xyz"},
                    "thoughtSignature": "SIG-FROM-GEMINI",
                },
            ],
        ),
    ]
    chunks = _parse_chunks(_collect(monkeypatch, sse))
    deltas = [
        tc
        for c in chunks
        for tc in (c.get("choices", [{}])[0].get("delta", {}) or {}).get("tool_calls", [])
    ]
    assert deltas, chunks
    sig = deltas[0].get("extra_content", {}).get("google", {}).get("thought_signature")
    assert sig == "SIG-FROM-GEMINI", deltas


def test_image_models_suppress_phantom_web_search_card(monkeypatch):
    """Image-guard-dropped googleSearch must emit no web_search tool_start/tool_end, so no phantom card."""
    sse = [_event([{"text": "drawn"}])]
    lines = _collect(
        monkeypatch,
        sse,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation", "web_search", "code_execution"],
    )
    chunks = _parse_chunks(lines)
    tool_evs = [
        ev
        for c in chunks
        for ev in [c.get("_toolEvent")]
        if isinstance(ev, dict) and ev.get("tool_name") == "web_search"
    ]
    assert tool_evs == [], tool_evs


def test_image_generation_tool_on_image_model_drops_text_tools(monkeypatch):
    """TEXT+IMAGE responseModalities must drop codeExecution; Gemini rejects text code tools with images."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = [
            "image_generation",
            "web_search",
            "code_execution",
        ],
    )
    assert "tools" not in captured["body"], captured["body"]
    assert captured["body"]["generationConfig"].get("responseModalities") == ["TEXT", "IMAGE"]


def test_prompt_feedback_block_reason_surfaces_as_error(monkeypatch):
    """`promptFeedback.blockReason` with zero candidates must produce an error
    chunk, not a silent empty assistant reply."""
    sse = [
        {
            "promptFeedback": {"blockReason": "SAFETY"},
        }
    ]
    chunks = _parse_chunks(_collect(monkeypatch, sse))
    error_chunks = [c for c in chunks if "error" in c]
    assert error_chunks, chunks
    assert "SAFETY" in (error_chunks[0].get("error", {}).get("message") or ""), error_chunks


def test_usage_chunk_includes_thoughts_tokens(monkeypatch):
    """Hidden thoughtsTokenCount is rolled into output_tokens so total_tokens reflects billable spend."""
    sse = [
        _event(
            [{"text": "ok"}],
            usage = {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 20,
                "totalTokenCount": 35,
            },
        ),
    ]
    chunks = _parse_chunks(_collect(monkeypatch, sse))
    usage_chunk = next((c for c in chunks if isinstance(c.get("usage"), dict)), None)
    assert usage_chunk is not None, chunks
    usage = usage_chunk["usage"]
    assert usage.get("prompt_tokens") == 10, usage
    # candidates 5 + thoughts 20 = 25; total 35.
    assert usage.get("completion_tokens") == 25, usage
    assert usage.get("total_tokens") == 35, usage


def test_web_search_forwarded_as_google_search_tool(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        enabled_tools = ["web_search"],
    )
    tools = captured["body"].get("tools") or []
    assert {"googleSearch": {}} in tools, tools


def test_code_execution_forwarded_as_code_execution_tool(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        enabled_tools = ["code_execution"],
    )
    tools = captured["body"].get("tools") or []
    assert {"codeExecution": {}} in tools, tools


def test_omitted_tools_leaves_body_untouched(monkeypatch):
    captured = _capture_body(monkeypatch, enabled_tools = [])
    assert "tools" not in captured["body"], captured["body"]


def test_cached_content_pass_through(monkeypatch):
    """A string cache id on enable_prompt_caching is forwarded verbatim."""
    cache_name = "cachedContents/abc123"
    captured = _capture_body(
        monkeypatch,
        enable_prompt_caching = cache_name,
    )
    assert captured["body"].get("cachedContent") == cache_name


def test_boolean_caching_does_not_set_cached_content(monkeypatch):
    """Unsloth's existing True/False signals shouldn't fabricate a cache id."""
    captured = _capture_body(monkeypatch, enable_prompt_caching = True)
    assert "cachedContent" not in captured["body"]


# ── image generation: request modalities + response translation ──────


def test_image_generation_tool_sets_response_modalities_on_image_model(monkeypatch):
    """image_generation sets responseModalities only on image-capable models; text-only models 400 on it."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation"],
    )
    assert captured["body"]["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


@pytest.mark.parametrize("enabled", [False, True])
def test_native_vertex_requests_image_output_only_when_enabled(monkeypatch, enabled):
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.1-flash-image",
        base_url = "https://aiplatform.googleapis.com/v1/publishers/google",
        enabled_tools = ["image_generation"] if enabled else [],
    )
    assert captured["body"]["generationConfig"]["responseModalities"] == (
        ["TEXT", "IMAGE"] if enabled else ["TEXT"]
    )
    assert (
        "/publishers/google/models/gemini-3.1-flash-image:streamGenerateContent" in captured["url"]
    )


def test_image_response_emits_image_b64_tool_event(monkeypatch):
    """`inlineData` parts become a tool_end with image_b64 + image_mime."""
    fake_b64 = base64.b64encode(b"PNG-BYTES").decode()
    sse = [
        _event(
            [{"inlineData": {"mimeType": "image/png", "data": fake_b64}}],
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 0},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        model = "gemini-2.5-flash-image",
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    starts = [e for e in tool_events if e.get("type") == "tool_start"]
    ends = [e for e in tool_events if e.get("type") == "tool_end"]
    image_starts = [e for e in starts if e.get("tool_name") == "image_generation"]
    image_ends = [e for e in ends if e.get("image_b64")]
    assert len(image_starts) == 1, tool_events
    assert len(image_ends) == 1, tool_events
    assert image_ends[0]["image_b64"] == fake_b64
    assert image_ends[0]["image_mime"] == "image/png"


def test_function_call_response_translates_to_tool_calls_delta(monkeypatch):
    """Gemini `functionCall` parts become OpenAI `tool_calls` delta chunks."""
    sse = [
        _event(
            [{"functionCall": {"name": "get_weather", "args": {"location": "Paris"}}}],
            usage = {"promptTokenCount": 12, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    tool_call_chunks = [
        c
        for c in chunks
        if "_toolEvent" not in c
        and any(
            (isinstance(ch.get("delta"), dict) and "tool_calls" in ch["delta"])
            for ch in c.get("choices", [])
        )
    ]
    assert len(tool_call_chunks) == 1, chunks
    tc = tool_call_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["function"]["name"] == "get_weather"
    args = json.loads(tc["function"]["arguments"])
    assert args == {"location": "Paris"}


def test_tool_message_translates_to_function_response_part(monkeypatch):
    """role=tool follow-ups are rewritten to functionResponse parts."""
    messages = [
        {"role": "user", "content": "Weather?"},
        _assistant_call("get_weather", json.dumps({"location": "Paris"})),
        {
            "role": "tool",
            "name": "get_weather",
            "content": json.dumps({"temp_c": 18, "summary": "Sunny"}),
        },
    ]
    captured = _capture_body(monkeypatch, messages = messages)
    contents = captured["body"]["contents"]
    # Gemini wraps a functionResponse as a role=user turn.
    last = contents[-1]
    assert last["role"] == "user", last
    fr = last["parts"][0].get("functionResponse")
    assert fr is not None, last
    assert fr["name"] == "get_weather"
    assert fr["response"] == {"temp_c": 18, "summary": "Sunny"}
    assistant_turn = [c for c in contents if c["role"] == "model"][0]
    fc_part = next(
        (p for p in assistant_turn["parts"] if "functionCall" in p),
        None,
    )
    assert fc_part is not None, assistant_turn
    assert fc_part["functionCall"]["name"] == "get_weather"
    assert fc_part["functionCall"]["args"] == {"location": "Paris"}


def test_parallel_function_calls_get_distinct_tool_call_indices(monkeypatch):
    """Each functionCall in one turn needs its own tool_calls index, since hardcoded index=0 merges
    parallel calls into one slot in OpenAI-style reassemblers."""
    sse = [
        _event(
            [
                {"functionCall": {"id": "call_alpha", "name": "search", "args": {"q": "alpha"}}},
                {"functionCall": {"id": "call_beta", "name": "search", "args": {"q": "beta"}}},
            ],
            usage = {"promptTokenCount": 8, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    tool_call_chunks = [
        c
        for c in chunks
        if "_toolEvent" not in c
        and any(
            (isinstance(ch.get("delta"), dict) and "tool_calls" in ch["delta"])
            for ch in c.get("choices", [])
        )
    ]
    assert len(tool_call_chunks) == 2, tool_call_chunks
    indices = [c["choices"][0]["delta"]["tool_calls"][0]["index"] for c in tool_call_chunks]
    assert indices == [0, 1], indices


def test_function_call_ids_forwarded_into_gemini_function_call_part(monkeypatch):
    """OpenAI tool_call id rides functionCall.id so parallel calls disambiguate."""
    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_alpha",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps({"q": "a"}),
                    },
                },
                {
                    "id": "call_beta",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps({"q": "b"}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_alpha",
            "content": json.dumps({"hits": ["A"]}),
        },
        {
            "role": "tool",
            "tool_call_id": "call_beta",
            "content": json.dumps({"hits": ["B"]}),
        },
    ]
    captured = _capture_body(monkeypatch, messages = messages)
    contents = captured["body"]["contents"]
    assistant_parts = next(c for c in contents if c["role"] == "model")["parts"]
    call_ids = [p["functionCall"]["id"] for p in assistant_parts if "functionCall" in p]
    assert call_ids == ["call_alpha", "call_beta"], assistant_parts
    response_ids = [
        p["functionResponse"]["id"] for c in contents for p in c["parts"] if "functionResponse" in p
    ]
    assert response_ids == ["call_alpha", "call_beta"], contents


def test_parse_gemini_models_translates_native_catalog():
    """Gemini's native /v1beta/models payload becomes OpenAI-shape entries."""
    payload = {
        "models": [
            {
                "name": "models/gemini-2.5-flash",
                "baseModelId": "gemini-2.5-flash",
                "displayName": "Gemini 2.5 Flash",
                "supportedGenerationMethods": [
                    "generateContent",
                    "streamGenerateContent",
                ],
            },
            {
                "name": "models/embedding-001",
                "supportedGenerationMethods": ["embedContent"],
            },
            {
                "name": "models/gemini-2.5-pro",
            },
        ]
    }
    out = ExternalProviderClient._parse_gemini_models(payload)
    ids = [m["id"] for m in out]
    assert "gemini-2.5-flash" in ids
    assert "gemini-2.5-pro" in ids
    assert "embedding-001" not in ids
    flash = next(m for m in out if m["id"] == "gemini-2.5-flash")
    assert flash["display_name"] == "Gemini 2.5 Flash"
    assert flash["owned_by"] == "google"


def test_code_execution_parts_translate_to_code_execution_tool_events(monkeypatch):
    """executableCode + codeExecutionResult parts emit code_execution events."""
    sse = [
        _event(
            [
                {"executableCode": {"language": "PYTHON", "code": "print(2+2)"}},
                {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "4\n"}},
            ],
            usage = {"promptTokenCount": 8, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(monkeypatch, sse, enabled_tools = ["code_execution"])
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    code_starts = [
        e
        for e in tool_events
        if e.get("type") == "tool_start" and e.get("tool_name") == "code_execution"
    ]
    code_ends = [
        e for e in tool_events if e.get("type") == "tool_end" and "4" in str(e.get("result", ""))
    ]
    assert len(code_starts) == 1, tool_events
    assert code_starts[0]["arguments"]["code"] == "print(2+2)"
    assert code_starts[0]["arguments"]["language"] == "python"
    assert len(code_ends) == 1, tool_events
    # Shared tool_call_id lets the frontend pair them into one CodeExecutionToolUI block.
    assert code_starts[0]["tool_call_id"] == code_ends[0]["tool_call_id"]


def test_code_execution_failure_outcome_surfaces_in_result(monkeypatch):
    """OUTCOME_FAILED is prefixed onto the result text so the UI shows it."""
    sse = [
        _event(
            [
                {"executableCode": {"language": "PYTHON", "code": "1/0"}},
                {
                    "codeExecutionResult": {
                        "outcome": "OUTCOME_FAILED",
                        "output": "ZeroDivisionError",
                    },
                },
            ],
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 2},
        ),
    ]
    lines = _collect(monkeypatch, sse, enabled_tools = ["code_execution"])
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    result_text = next(
        (e["result"] for e in tool_events if e.get("type") == "tool_end"),
        "",
    )
    assert "OUTCOME_FAILED" in result_text
    assert "ZeroDivisionError" in result_text


def test_tool_message_recovers_name_from_tool_call_id(monkeypatch):
    """When name is omitted, recover it from the matching tool_call_id."""
    messages = [
        {"role": "user", "content": "Weather?"},
        _assistant_call("get_weather", json.dumps({"location": "Paris"}), id = "call_xyz"),
        {
            "role": "tool",
            "tool_call_id": "call_xyz",
            "content": json.dumps({"temp_c": 18}),
        },
    ]
    captured = _capture_body(monkeypatch, messages = messages)
    contents = captured["body"]["contents"]
    last = contents[-1]
    fr = last["parts"][0].get("functionResponse")
    assert fr is not None, last
    assert (
        fr["name"] == "get_weather"
    ), "name should fall back to the prior tool_call's function name"


def test_usage_chunk_translates_gemini_token_counts(monkeypatch):
    sse = [
        _event(
            [{"text": "ok"}],
            usage = {
                "promptTokenCount": 1234,
                "candidatesTokenCount": 56,
                "cachedContentTokenCount": 1000,
            },
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    usage_chunks = [c for c in chunks if c.get("choices") == [] and "usage" in c]
    assert len(usage_chunks) == 1, chunks
    usage = usage_chunks[0]["usage"]
    assert usage["prompt_tokens"] == 1234
    assert usage["completion_tokens"] == 56
    assert usage["total_tokens"] == 1290
    assert usage["prompt_tokens_details"]["cached_tokens"] == 1000


def test_vision_data_url_translates_to_inline_data(monkeypatch):
    fake = base64.b64encode(b"JPGBYTES").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{fake}",
                    },
                },
            ],
        }
    ]
    captured = _capture_body(monkeypatch, messages = messages)
    parts = captured["body"]["contents"][0]["parts"]
    inline_parts = [p for p in parts if "inlineData" in p]
    assert len(inline_parts) == 1, parts
    assert inline_parts[0]["inlineData"] == {"mimeType": "image/jpeg", "data": fake}


def _image_turns(images: list[bytes]) -> list[dict]:
    messages: list[dict] = []
    for idx, image in enumerate(images):
        data_url = f"data:image/jpeg;base64,{base64.b64encode(image).decode()}"
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"photo {idx + 1}"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        )
        messages.append({"role": "assistant", "content": f"reply {idx + 1}"})
    return messages[:-1]


def _turns_with_image(captured) -> list[bool]:
    return [
        any("inlineData" in p for p in c["parts"])
        for c in captured["body"]["contents"]
        if c["role"] == "user"
    ]


@pytest.mark.parametrize(
    "image_sizes, limit",
    [([8] * 9, "8 images"), ([7_400_000, 7_400_000], "14 MiB")],
)
def test_an_over_budget_current_turn_does_not_reach_gemini(monkeypatch, image_sizes, limit):
    parts = [{"type": "text", "text": "Compare these"}]
    parts.extend(
        _image_turns([bytes(size) for size in image_sizes])[i]["content"][1]
        for i in range(0, len(image_sizes) * 2 - 1, 2)
    )
    messages = [{"role": "user", "content": parts}]
    assert "body" not in _capture_body(monkeypatch, messages = messages)
    assert any(limit in line for line in _collect(monkeypatch, [], messages = messages))


def test_newest_image_survives_the_per_request_image_count_cap(monkeypatch):
    messages = _image_turns([f"JPG{idx}".encode() for idx in range(10)])
    captured = _capture_body(monkeypatch, messages = messages)
    assert _turns_with_image(captured) == [False, False] + [True] * 8


def test_newest_image_survives_the_per_request_image_byte_cap(monkeypatch):
    messages = _image_turns([bytes([idx]) * (5 * 1024 * 1024) for idx in range(3)])
    captured = _capture_body(monkeypatch, messages = messages)
    assert _turns_with_image(captured) == [False, True, True]


# ── finish reason mapping ────────────────────────────────────────────


@pytest.mark.parametrize(
    "gemini_reason, openai_reason",
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("PROHIBITED_CONTENT", "content_filter"),
    ],
)
def test_finish_reason_translation(monkeypatch, gemini_reason, openai_reason):
    sse = [
        _event(
            [{"text": "x"}],
            finish_reason = gemini_reason,
            usage = {"promptTokenCount": 1, "candidatesTokenCount": 1},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    finish_chunks = [
        c for c in chunks if any(ch.get("finish_reason") for ch in c.get("choices", []))
    ]
    assert any(
        ch["choices"][0]["finish_reason"] == openai_reason for ch in finish_chunks
    ), finish_chunks


def test_grounding_metadata_surfaces_as_tool_end_citations(monkeypatch):
    """`groundingMetadata.groundingChunks[].web` -> tool_end result block."""
    sse = [
        _event(
            [{"text": "Answer with sources."}],
            groundingMetadata = {
                "groundingChunks": [
                    {"web": {"uri": "https://example.com/a", "title": "Example A"}},
                    {"web": {"uri": "https://example.com/b", "title": "Example B"}},
                ],
            },
            usage = {"promptTokenCount": 7, "candidatesTokenCount": 3},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        enabled_tools = ["web_search"],
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    web_search_ends = [
        e
        for e in tool_events
        if e.get("type") == "tool_end" and e.get("tool_call_id") == "gemini_web_search"
    ]
    assert len(web_search_ends) == 1, tool_events
    result = web_search_ends[0]["result"]
    assert "https://example.com/a" in result
    assert "https://example.com/b" in result
    assert "Example A" in result
    assert "Example B" in result


def test_custom_gemini_proxy_base_url_not_rewritten():
    """Only the Google-hosted /v1beta/openai base is normalized; a custom
    gateway whose path ends in /openai must be left alone."""
    client = ExternalProviderClient(
        provider_type = "gemini",
        base_url = "https://proxy.example.com/team/openai",
        api_key = "AIza-test-key",
    )
    assert client.base_url == "https://proxy.example.com/team/openai"


def test_custom_gemini_proxy_uses_openai_dispatch():
    """Any non-Google Gemini base (LiteLLM, custom OpenAI-compat routers) must
    route through the OpenAI-compatible forwarder, not the native translator.
    Auth uses Authorization: Bearer ..., not x-goog-api-key."""
    for base in (
        "https://proxy.example.com/team/openai",
        "https://proxy.example.com/v1",
        "https://litellm.internal.example/v1",
    ):
        client = ExternalProviderClient(
            provider_type = "gemini",
            base_url = base,
            api_key = "AIza-test-key",
        )
        assert client._is_openai_compatible() is True, base
        headers = client._auth_headers()
        assert "x-goog-api-key" not in {k.lower() for k in headers}, (base, headers)
        assert headers["Authorization"] == "Bearer AIza-test-key", (base, headers)


def test_google_hosted_gemini_still_uses_native_dispatch():
    """Google-hosted Gemini keeps native dispatch + x-goog-api-key auth."""
    client = ExternalProviderClient(
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
        api_key = "AIza-test-key",
    )
    assert client._is_openai_compatible() is False
    headers = client._auth_headers()
    assert headers.get("x-goog-api-key") == "AIza-test-key", headers


def test_invalid_gemini_model_id_rejected_before_request(monkeypatch):
    """Path-traversal model ids must be rejected before URL interpolation, so the configured API key
    never reaches unintended Gemini endpoints."""

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            content = _gemini_sse([]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    out: list[str] = []

    async def run():
        client = _make_gemini_client()
        async for line in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "../cachedContents/leak",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
        ):
            out.append(line)
        await client.close()

    _drive(run())
    assert captured == [], captured
    error_lines = [line for line in out if '"error"' in line]
    assert error_lines, out


def test_top_k_omitted_when_not_explicit_default_for_gemini(monkeypatch):
    """top_k=None means "use provider default"; helper must not emit `topK` in
    generationConfig when the caller didn't pass it."""
    captured = _capture_body(monkeypatch, top_k = None)
    assert "topK" not in captured["body"]["generationConfig"], captured["body"]


def test_text_model_image_generation_tool_silently_dropped(monkeypatch):
    """A stale `enabled_tools=["image_generation"]` on a text-only Gemini
    model (e.g. gemini-2.5-flash) must NOT switch the request into image mode
    -- Google's API 400s on responseModalities for text models."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash",
        enabled_tools = ["image_generation"],
    )
    gc = captured["body"]["generationConfig"]
    assert "responseModalities" not in gc, gc


def test_empty_text_part_with_thought_signature_emits_extra_content(monkeypatch):
    """Gemini 3 can ship a content-free fragment whose only payload is
    `thoughtSignature`. The translator must still surface it on a
    delta.extra_content envelope so the next turn can replay it."""
    sse = [
        _event(
            [{"text": "answer"}, {"thoughtSignature": "SIG-FINAL"}],
            usage = {"promptTokenCount": 2, "candidatesTokenCount": 1},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    extra_carriers = [
        c
        for c in chunks
        if c.get("choices")
        and c["choices"][0]["delta"].get("extra_content")
        == {
            "google": {
                "thought_signature": "SIG-FINAL",
                "answer_part": {"text": "", "thought_signature": "SIG-FINAL"},
            }
        }
    ]
    assert extra_carriers, chunks


def test_answer_part_boundaries_surface_even_when_unsigned(monkeypatch):
    sse = [
        _event(
            [
                {"text": "first"},
                {"text": "second", "thoughtSignature": "SIG-SECOND"},
                {"thoughtSignature": "SIG-EMPTY"},
            ],
            usage = {"promptTokenCount": 2, "candidatesTokenCount": 2},
        ),
    ]
    deltas = [
        chunk["choices"][0]["delta"]
        for chunk in _parse_chunks(_collect(monkeypatch, sse))
        if chunk.get("choices") and chunk["choices"][0].get("delta")
    ]
    answer_parts = [
        delta["extra_content"]["google"]["answer_part"]
        for delta in deltas
        if (delta.get("extra_content") or {}).get("google", {}).get("answer_part") is not None
    ]
    assert answer_parts == [
        {"text": "first"},
        {"text": "second", "thought_signature": "SIG-SECOND"},
        {"text": "", "thought_signature": "SIG-EMPTY"},
    ]


def test_enable_prompt_caching_false_string_coerces_to_bool():
    """Widening the field to Union[bool,str] must keep coercing 'false' to False so existing callers
    still opt out of caching."""
    from models.inference import ChatCompletionRequest

    msg = {"role": "user", "content": "hi"}
    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [msg],
            "enable_prompt_caching": "false",
        }
    )
    assert req.enable_prompt_caching is False, req.enable_prompt_caching

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [msg],
            "enable_prompt_caching": "true",
        }
    )
    assert req.enable_prompt_caching is True

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [msg],
            "enable_prompt_caching": "cachedContents/abc123",
        }
    )
    assert req.enable_prompt_caching == "cachedContents/abc123"


def test_legacy_google_openai_base_url_is_rewritten():
    """The Google-hosted /v1beta/openai legacy base IS still rewritten."""
    client = ExternalProviderClient(
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key = "AIza-test-key",
    )
    assert client.base_url == "https://generativelanguage.googleapis.com/v1beta"


def test_remote_image_url_downloads_and_inlines_as_base64(monkeypatch):
    """Arbitrary public HTTPS image URLs cannot go out as Gemini fileData, which is reserved for
    Files API URIs and YouTube; fetch and inline as base64."""
    image_bytes = b"FAKEPNGBYTES"

    async def fake_fetch(
        url,
        fallback_mime,
        max_bytes = None,
    ):
        assert url == "https://cdn.example.com/diagram.png"
        return ("image/png", base64.b64encode(image_bytes).decode("ascii"))

    monkeypatch.setattr(ep_mod, "_safe_fetch_image_for_gemini", fake_fetch)
    captured = _capture_body(
        monkeypatch,
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://cdn.example.com/diagram.png",
                        },
                    },
                ],
            }
        ],
    )
    parts = captured["body"]["contents"][-1]["parts"]
    inline = next((p for p in parts if "inlineData" in p), None)
    assert inline is not None, parts
    assert inline["inlineData"]["mimeType"] == "image/png"
    assert inline["inlineData"]["data"] == base64.b64encode(image_bytes).decode()
    assert not any("fileData" in p for p in parts), parts


def test_remote_image_url_dropped_when_fetch_returns_none(monkeypatch):
    """If the SSRF guard rejects an image URL (private host, non-https, oversize, non-image), the
    part is silently dropped, not sent as raw bytes or a fileData fallback."""

    async def fake_fetch_reject(
        url,
        fallback_mime,
        max_bytes = None,
    ):
        return None

    monkeypatch.setattr(ep_mod, "_safe_fetch_image_for_gemini", fake_fetch_reject)
    captured = _capture_body(
        monkeypatch,
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "http://10.0.0.5/private.png"},
                    },
                ],
            }
        ],
    )
    parts = captured["body"]["contents"][-1]["parts"]
    assert not any("inlineData" in p for p in parts), parts
    assert not any("fileData" in p for p in parts), parts


def test_safe_fetch_image_rejects_non_https():
    """SSRF guard: only https URLs may be fetched."""
    res = asyncio.new_event_loop().run_until_complete(
        ep_mod._safe_fetch_image_for_gemini("http://cdn.example.com/x.png", "image/png")
    )
    assert res is None


def test_safe_fetch_image_rejects_loopback_ip_literal():
    """SSRF guard refuses loopback and private IP literals before any network call."""
    for url in (
        "https://127.0.0.1/x.png",
        "https://[::1]/x.png",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/x.png",
        "https://192.168.1.1/x.png",
    ):
        res = asyncio.new_event_loop().run_until_complete(
            ep_mod._safe_fetch_image_for_gemini(url, "image/png")
        )
        assert res is None, url


def test_safe_fetch_image_rejects_resolved_private_host(monkeypatch):
    """SSRF guard: if a hostname resolves to a private IP, refuse."""
    import socket

    def fake_getaddrinfo(host, *_args, **_kwargs):
        return [(socket.AF_INET, None, None, "", ("10.0.0.5", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    res = asyncio.new_event_loop().run_until_complete(
        ep_mod._safe_fetch_image_for_gemini("https://internal.example/x.png", "image/png")
    )
    assert res is None


def test_youtube_and_files_api_uris_stay_as_file_data(monkeypatch):
    """Round 14: YouTube URLs and generativelanguage.googleapis.com Files API
    URIs are the documented `fileData.fileUri` paths and must NOT be
    downloaded; arbitrary public URLs do get fetched."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _gemini_sse(
                [_event([{"text": "ok"}], usage = {"promptTokenCount": 1, "candidatesTokenCount": 1})]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        async for _ in client.stream_chat_completion(
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "explain"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://www.youtube.com/watch?v=abc123",
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://generativelanguage.googleapis.com/v1beta/files/abc",
                            },
                        },
                    ],
                }
            ],
            model = "gemini-2.5-flash",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())
    parts = captured["body"]["contents"][-1]["parts"]
    file_uris = [p["fileData"]["fileUri"] for p in parts if "fileData" in p]
    assert "https://www.youtube.com/watch?v=abc123" in file_uris, parts
    assert "https://generativelanguage.googleapis.com/v1beta/files/abc" in file_uris, parts


def test_tool_use_prompt_tokens_added_to_input_tokens(monkeypatch):
    """`toolUsePromptTokenCount` must roll into the OpenAI prompt total --
    else tool turns silently undercount input tokens."""
    sse = [
        _event(
            [{"text": "result"}],
            usage = {
                "promptTokenCount": 10,
                "toolUsePromptTokenCount": 100,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 2,
            },
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    usage_chunks = [c for c in chunks if c.get("usage")]
    assert len(usage_chunks) == 1, chunks
    usage = usage_chunks[0]["usage"]
    assert usage["prompt_tokens"] == 110, usage
    assert usage["completion_tokens"] == 7, usage
    assert usage["total_tokens"] == 117, usage
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 2, usage


def test_usage_chunk_reasoning_tokens_surfaced(monkeypatch):
    """thoughtsTokenCount must surface as
    completion_tokens_details.reasoning_tokens in the emitted OpenAI usage
    chunk."""
    sse = [
        _event(
            [{"text": "ok"}],
            usage = {"promptTokenCount": 8, "candidatesTokenCount": 5, "thoughtsTokenCount": 20},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    usage_chunks = [c for c in chunks if c.get("usage")]
    assert len(usage_chunks) == 1, chunks
    usage = usage_chunks[0]["usage"]
    assert usage["completion_tokens"] == 25, usage
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 20, usage


def test_prompt_block_pairs_web_search_tool_end(monkeypatch):
    """When `promptFeedback.blockReason` triggers after the synthetic
    web_search tool_start, the helper must emit a matching tool_end so the UI
    doesn't leave a "searching..." spinner stuck on screen."""
    sse = [
        {"promptFeedback": {"blockReason": "SAFETY"}},
    ]
    lines = _collect(
        monkeypatch,
        sse,
        enabled_tools = ["web_search"],
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    starts = [e for e in tool_events if e.get("type") == "tool_start"]
    ends = [e for e in tool_events if e.get("type") == "tool_end"]
    assert len(starts) == 1, tool_events
    assert len(ends) == 1, tool_events
    assert ends[0]["tool_call_id"] == "gemini_web_search"
    assert "aborted" in ends[0]["result"]
    error_chunks = [c for c in chunks if c.get("error")]
    assert error_chunks, chunks


def test_code_execution_tool_events_stow_native_part(monkeypatch):
    """executableCode / codeExecutionResult must round-trip native ids and
    thoughtSignature in google.native_part so follow-up turns can replay
    Gemini's required history shape."""
    sse = [
        _event(
            [
                {
                    "executableCode": {"id": "code_a", "language": "PYTHON", "code": "print(1+1)"},
                    "thoughtSignature": "SIG-CODE",
                },
                {
                    "codeExecutionResult": {
                        "id": "result_a",
                        "outcome": "OUTCOME_OK",
                        "output": "2\n",
                    },
                },
            ],
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        enabled_tools = ["code_execution"],
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    starts = [e for e in tool_events if e.get("type") == "tool_start"]
    ends = [e for e in tool_events if e.get("type") == "tool_end"]
    code_start = next(
        (e for e in starts if e.get("tool_name") == "code_execution"),
        None,
    )
    code_end = next(iter(ends), None)
    assert code_start is not None, starts
    assert code_start["tool_call_id"] == "code_a", code_start
    native = code_start["arguments"]["google"]["native_part"]
    # native_part is an ordered parts list so per-part thoughtSignature survives the frontend merge.
    start_parts = native["parts"]
    assert start_parts[0]["executableCode"]["id"] == "code_a"
    assert start_parts[0]["thoughtSignature"] == "SIG-CODE"
    assert code_end is not None, ends
    assert code_end["tool_call_id"] == "code_a", code_end
    native_end = code_end["google"]["native_part"]
    end_parts = native_end["parts"]
    assert end_parts[0]["codeExecutionResult"]["id"] == "result_a"


def test_inline_image_tool_end_carries_thought_signature(monkeypatch):
    """Inline image parts with thoughtSignature must persist it on the emitted
    tool_end so Gemini 3 image editing can echo it back."""
    sse = [
        _event(
            [
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(b"PNG").decode(),
                    },
                    "thoughtSignature": "SIG-IMG",
                },
            ],
            usage = {"promptTokenCount": 4, "candidatesTokenCount": 1},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        model = "gemini-2.5-flash-image",
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    image_ends = [e for e in tool_events if e.get("type") == "tool_end" and e.get("image_b64")]
    assert image_ends, tool_events
    assert image_ends[0]["google"]["thought_signature"] == "SIG-IMG"
    # Multi-turn edits replay inlineData with its thoughtSignature from google.native_part.parts.
    native = image_ends[0]["google"]["native_part"]
    image_parts = native["parts"]
    assert image_parts[0]["inlineData"]["mimeType"] == "image/png"
    assert image_parts[0]["inlineData"]["data"] == base64.b64encode(b"PNG").decode()
    assert image_parts[0]["thoughtSignature"] == "SIG-IMG"


def test_code_execution_plot_attaches_inline_image_native_part(monkeypatch):
    """A code_execution turn that returns a matplotlib plot must stow the
    plot's inlineData on the secondary tool_end so the follow-up turn can
    replay the image alongside executableCode and codeExecutionResult."""
    plot_data = base64.b64encode(b"PLOT").decode()
    sse = [
        _event(
            [
                {
                    "executableCode": {
                        "id": "code_a",
                        "language": "PYTHON",
                        "code": "plt.plot([0,1])",
                    },
                },
                {"codeExecutionResult": {"id": "result_a", "outcome": "OUTCOME_OK", "output": ""}},
                {"inlineData": {"mimeType": "image/png", "data": plot_data}},
            ],
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        enabled_tools = ["code_execution"],
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    code_ends = [
        e for e in tool_events if e.get("type") == "tool_end" and e.get("tool_call_id") == "code_a"
    ]
    # The plot tool_end needs native inlineData so the frontend merge keeps all parts on one card.
    assert len(code_ends) == 2, code_ends
    image_end = next(
        (e for e in code_ends if "__IMAGES__:" in (e.get("result") or "")),
        None,
    )
    assert image_end is not None, code_ends
    native = image_end["google"]["native_part"]
    plot_parts = native["parts"]
    assert plot_parts[0]["inlineData"]["mimeType"] == "image/png"
    assert plot_parts[0]["inlineData"]["data"] == plot_data


def test_text_chunk_carries_thought_signature(monkeypatch):
    """Text parts with thoughtSignature surface it on delta.extra_content so
    frontend persistence can replay it on the follow-up turn."""
    sse = [
        _event(
            [{"text": "hello", "thoughtSignature": "SIG-TEXT"}],
            usage = {"promptTokenCount": 2, "candidatesTokenCount": 1},
        ),
    ]
    lines = _collect(monkeypatch, sse)
    chunks = _parse_chunks(lines)
    text_chunks = [
        c for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("content") == "hello"
    ]
    assert text_chunks, chunks
    extra = text_chunks[0]["choices"][0]["delta"].get("extra_content")
    assert extra == {
        "google": {
            "thought_signature": "SIG-TEXT",
            "answer_part": {"text": "hello", "thought_signature": "SIG-TEXT"},
        }
    }, text_chunks


def test_openai_tools_translated_into_function_declarations(monkeypatch):
    """Standard ChatCompletionRequest.tools must be forwarded into Gemini's
    tools[].functionDeclarations envelope."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(
            name = "get_weather",
            description = "Look up the weather for a city.",
            parameters = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
        tool_choice = {"type": "function", "function": {"name": "get_weather"}},
    )
    tools_arr = captured["body"].get("tools") or []
    fn_decls = [t for t in tools_arr if "functionDeclarations" in t]
    assert fn_decls, captured["body"]
    decls = fn_decls[0]["functionDeclarations"]
    assert decls[0]["name"] == "get_weather"
    assert decls[0]["parameters"]["properties"]["city"]["type"] == "string"
    tool_config = captured["body"].get("toolConfig")
    assert tool_config is not None, captured["body"]
    fcc = tool_config["functionCallingConfig"]
    assert fcc["mode"] == "ANY"
    assert fcc["allowedFunctionNames"] == ["get_weather"]


def test_tool_choice_auto_maps_to_function_calling_mode_auto(monkeypatch):
    """tool_choice="auto" maps to toolConfig.functionCallingConfig.mode."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(name = "noop", parameters = {"type": "object"}),
        tool_choice = "auto",
    )
    fcc = captured["body"]["toolConfig"]["functionCallingConfig"]
    assert fcc["mode"] == "AUTO"
    assert "allowedFunctionNames" not in fcc


def test_code_exec_inline_image_attaches_to_code_execution_card(monkeypatch):
    """A codeExecution inline plot attaches to the code_execution tool_end card via the __IMAGES__
    marker."""
    sse = [
        _event(
            [
                {
                    "executableCode": {
                        "id": "code_plot",
                        "language": "PYTHON",
                        "code": "import matplotlib.pyplot as plt; plt.plot([1,2,3]); plt.savefig('out.png')",
                    },
                },
                {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "saved"}},
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(b"PNGDATA").decode(),
                    },
                },
            ],
            usage = {"promptTokenCount": 5, "candidatesTokenCount": 4},
        ),
    ]
    lines = _collect(
        monkeypatch,
        sse,
        enabled_tools = ["code_execution"],
    )
    chunks = _parse_chunks(lines)
    tool_events = [c["_toolEvent"] for c in chunks if "_toolEvent" in c]
    image_starts = [
        e
        for e in tool_events
        if e.get("type") == "tool_start" and e.get("tool_name") == "image_generation"
    ]
    assert not image_starts, tool_events
    code_ends = [
        e
        for e in tool_events
        if e.get("type") == "tool_end" and e.get("tool_call_id") == "code_plot"
    ]
    assert code_ends, tool_events
    final_result = code_ends[-1]["result"]
    assert "__IMAGES__:" in final_result, code_ends
    assert "data:image/png;base64," in final_result, code_ends


def test_code_execution_tool_call_replays_native_executable_code(monkeypatch):
    """code_execution tool_call replays stored native_part parts, not a generic functionCall."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "compute 2+2"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "code_a",
                        "type": "function",
                        "function": {
                            "name": "code_execution",
                            "arguments": "{}",
                        },
                        "extra_content": {
                            "google": {
                                "native_part": {
                                    "executableCode": {
                                        "id": "code_a",
                                        "language": "PYTHON",
                                        "code": "print(2+2)",
                                    },
                                    "codeExecutionResult": {
                                        "outcome": "OUTCOME_OK",
                                        "output": "4\n",
                                    },
                                    "thoughtSignature": "SIG-CODE",
                                },
                            },
                        },
                    },
                ],
            },
            {"role": "user", "content": "what was that result"},
        ],
    )
    assistant_turn = captured["body"]["contents"][1]
    assert assistant_turn["role"] == "model"
    parts = assistant_turn["parts"]
    native_keys = [list(p.keys())[0] for p in parts if isinstance(p, dict)]
    assert "executableCode" in native_keys, parts
    assert "codeExecutionResult" in native_keys, parts
    assert not any(
        "functionCall" in p and (p["functionCall"] or {}).get("name") == "code_execution"
        for p in parts
    ), parts
    exec_part = next(p for p in parts if "executableCode" in p)
    assert exec_part.get("thoughtSignature") == "SIG-CODE", exec_part


def test_image_generation_tool_call_replays_native_inline_data(monkeypatch):
    """image_generation tool_call replays its stored inlineData as a native part, not functionCall."""
    pixel = base64.b64encode(b"PNG").decode()
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        messages = [
            {"role": "user", "content": "make a circle"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "img_a",
                        "type": "function",
                        "function": {
                            "name": "image_generation",
                            "arguments": "{}",
                        },
                        "extra_content": {
                            "google": {
                                "native_part": {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": pixel,
                                    },
                                    "thoughtSignature": "SIG-IMG",
                                },
                            },
                        },
                    },
                ],
            },
            {"role": "user", "content": "now make it blue"},
        ],
    )
    assistant_turn = captured["body"]["contents"][1]
    assert assistant_turn["role"] == "model"
    parts = assistant_turn["parts"]
    inline_parts = [p for p in parts if "inlineData" in p]
    assert inline_parts, parts
    assert inline_parts[0]["inlineData"]["mimeType"] == "image/png"
    assert inline_parts[0]["inlineData"]["data"] == pixel
    assert inline_parts[0].get("thoughtSignature") == "SIG-IMG", inline_parts
    assert not any(
        "functionCall" in p and (p["functionCall"] or {}).get("name") == "image_generation"
        for p in parts
    ), parts


def test_assistant_text_thought_signature_replays_on_outbound_text_part(monkeypatch):
    """Replayed thought_signature lands on the last text part; Gemini 3 rejects dropped signatures."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "hello"},
                ],
                "extra_content": {
                    "google": {"thought_signature": "SIG-TEXT"},
                },
            },
            {"role": "user", "content": "again"},
        ],
    )
    assistant_turn = captured["body"]["contents"][1]
    assert assistant_turn["role"] == "model"
    parts = assistant_turn["parts"]
    text_parts = [p for p in parts if "text" in p]
    assert text_parts, parts
    assert text_parts[-1].get("thoughtSignature") == "SIG-TEXT", text_parts


def test_assistant_answer_parts_replay_exact_signed_boundaries(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "firstsecond",
                "extra_content": {
                    "google": {
                        "answer_parts": [
                            {"text": "first"},
                            {"text": "second", "thought_signature": "SIG-SECOND"},
                            {"text": "", "thought_signature": "SIG-EMPTY"},
                        ],
                    },
                },
            },
            {"role": "user", "content": "again"},
        ],
    )
    assert captured["body"]["contents"][1]["parts"] == [
        {"text": "first"},
        {"text": "second", "thoughtSignature": "SIG-SECOND"},
        {"text": "", "thoughtSignature": "SIG-EMPTY"},
    ]


def test_assistant_thought_parts_replay_exact_boundaries_before_answer(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "the answer",
                "extra_content": {
                    "google": {
                        "thought_parts": [
                            {"text": "unsigned preface"},
                            {
                                "text": "consider the clues",
                                "thought_signature": "SIG-THOUGHT-1",
                            },
                            {
                                "text": "check the conclusion",
                                "thought_signature": "SIG-THOUGHT-2",
                            },
                        ]
                    }
                },
            },
            {"role": "user", "content": "again"},
        ],
    )
    parts = captured["body"]["contents"][1]["parts"]
    assert parts[0] == {"text": "unsigned preface", "thought": True}
    assert parts[1] == {
        "text": "consider the clues",
        "thought": True,
        "thoughtSignature": "SIG-THOUGHT-1",
    }
    assert parts[2] == {
        "text": "check the conclusion",
        "thought": True,
        "thoughtSignature": "SIG-THOUGHT-2",
    }
    assert parts[3] == {"text": "the answer"}


def test_function_declarations_strip_openai_only_schema_keys(monkeypatch):
    """Gemini rejects OpenAI-only schema keys like additionalProperties and $schema; they are stripped."""
    captured = _capture_body(
        monkeypatch,
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a value.",
                    "parameters": {
                        "type": "object",
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "additionalProperties": False,
                        "strict": True,
                        "properties": {
                            "key": {
                                "type": "string",
                                "additionalProperties": False,
                            },
                        },
                        "required": ["key"],
                    },
                },
            }
        ],
    )
    decls = _function_declarations(captured)
    assert decls is not None, captured["body"]
    params = decls[0]["parameters"]
    assert "additionalProperties" not in params
    assert "$schema" not in params
    assert "strict" not in params
    assert params["type"] == "object"
    assert params["properties"]["key"]["type"] == "string"
    assert "additionalProperties" not in params["properties"]["key"]
    assert params["required"] == ["key"]


def test_function_declarations_inline_local_refs_into_gemini_schema(monkeypatch):
    """Gemini's schema subset has no $ref, so local #/$defs pointers must be inlined, not dropped to {}."""
    captured = _capture_body(
        monkeypatch,
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "set_user",
                    "description": "Persist a user.",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Address": {
                                "type": "object",
                                "properties": {
                                    "street": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                                "required": ["street", "zip"],
                            },
                        },
                        "properties": {
                            "name": {"type": "string"},
                            "address": {"$ref": "#/$defs/Address"},
                        },
                        "required": ["name", "address"],
                    },
                },
            }
        ],
    )
    decls = _function_declarations(captured)
    assert decls is not None, captured["body"]
    params = decls[0]["parameters"]
    assert "$defs" not in params
    address = params["properties"]["address"]
    assert address.get("type") == "object", address
    assert address.get("properties", {}).get("street", {}).get("type") == "string"
    assert address.get("properties", {}).get("zip", {}).get("type") == "string"
    assert address.get("required") == ["street", "zip"]


def test_function_declarations_inline_local_refs_in_anyof_and_items(monkeypatch):
    """The recursive inliner must reach through `anyOf` branches and `items`
    (array element schemas), not just top-level property refs."""
    captured = _capture_body(
        monkeypatch,
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bulk_set",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Address": {
                                "type": "object",
                                "properties": {"zip": {"type": "string"}},
                                "required": ["zip"],
                            },
                        },
                        "properties": {
                            "primary": {
                                "anyOf": [
                                    {"$ref": "#/$defs/Address"},
                                    {"type": "null"},
                                ],
                            },
                            "extras": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/Address"},
                            },
                        },
                    },
                },
            }
        ],
    )
    decls = _function_declarations(captured)
    assert decls is not None
    params = decls[0]["parameters"]
    primary = params["properties"]["primary"]
    # anyOf [X, null] collapses to inline X with nullable: true.
    assert primary.get("nullable") is True
    assert primary.get("type") == "object"
    assert primary.get("properties", {}).get("zip", {}).get("type") == "string"
    extras = params["properties"]["extras"]
    assert extras.get("type") == "array"
    assert extras.get("items", {}).get("type") == "object"
    assert extras.get("items", {}).get("properties", {}).get("zip", {}).get("type") == "string"


def test_function_declarations_self_referential_schema_terminates(monkeypatch):
    """Cyclic JSON Schemas must not infinite-loop: the inliner tracks refs in flight and
    short-circuits a cycle to {}."""
    captured = _capture_body(
        monkeypatch,
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "set_tree",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Node": {
                                "type": "object",
                                "properties": {
                                    "value": {"type": "string"},
                                    "children": {
                                        "type": "array",
                                        "items": {"$ref": "#/$defs/Node"},
                                    },
                                },
                            },
                        },
                        "properties": {
                            "root": {"$ref": "#/$defs/Node"},
                        },
                    },
                },
            }
        ],
    )
    decls = _function_declarations(captured)
    assert decls is not None
    root = decls[0]["parameters"]["properties"]["root"]
    assert root.get("type") == "object"
    assert root.get("properties", {}).get("value", {}).get("type") == "string"


def test_gemini_native_skips_orphan_function_response_for_dropped_builtin(monkeypatch):
    """Replies to dropped synthetic builtins are dropped too, or an orphan functionResponse 400s Gemini."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "user", "content": "search please"},
                _assistant_call("web_search", '{"_server_tool": true, "query": "x"}', id = "call_s"),
                {
                    "role": "tool",
                    "tool_call_id": "call_s",
                    "content": "[search result]",
                },
                {"role": "user", "content": "again"},
            ],
            "max_tokens": 64,
            "stream": True,
        }
    )
    built = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    captured = _capture_body(monkeypatch, messages = built)
    contents = captured["body"].get("contents") or []
    for entry in contents:
        for part in entry.get("parts", []):
            fr = part.get("functionResponse")
            if isinstance(fr, dict):
                assert fr.get("name") != "web_search", contents


def test_gemini_native_skips_orphan_function_response_for_native_part_replay(monkeypatch):
    """Replies to native-replayed code_execution/image_generation calls must not become functionResponse."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "plot something"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {
                            "name": "code_execution",
                            "arguments": "{}",
                        },
                        "extra_content": {
                            "google": {
                                "native_part": {
                                    "parts": [
                                        {
                                            "executableCode": {
                                                "language": "PYTHON",
                                                "code": "print(2)",
                                            }
                                        },
                                        {
                                            "codeExecutionResult": {
                                                "outcome": "OUTCOME_OK",
                                                "output": "2\n",
                                            }
                                        },
                                    ]
                                }
                            }
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_a",
                "name": "code_execution",
                "content": "2",
            },
            {"role": "user", "content": "next"},
        ],
    )
    contents = captured["body"].get("contents") or []
    saw_native = False
    for entry in contents:
        for part in entry.get("parts", []):
            if "executableCode" in part or "codeExecutionResult" in part:
                saw_native = True
            fr = part.get("functionResponse")
            if isinstance(fr, dict):
                assert fr.get("name") != "code_execution", contents
    assert saw_native, contents


def test_gemini_native_part_falls_back_to_args_google(monkeypatch):
    """native_part also round-trips via function.arguments.google, so replay must fall back to it."""
    import json as _json

    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "draw a cat"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_img",
                        "type": "function",
                        "function": {
                            "name": "image_generation",
                            "arguments": _json.dumps(
                                {
                                    "google": {
                                        "native_part": {
                                            "parts": [
                                                {
                                                    "inlineData": {
                                                        "mimeType": "image/png",
                                                        "data": "AAAA",
                                                    }
                                                }
                                            ]
                                        }
                                    }
                                }
                            ),
                        },
                    }
                ],
            },
            {"role": "user", "content": "now make it a dog"},
        ],
    )
    contents = captured["body"].get("contents") or []
    saw_inline = False
    for entry in contents:
        for part in entry.get("parts", []):
            if "inlineData" in part:
                saw_inline = True
    assert saw_inline, contents


def test_gemini_native_skips_synthetic_server_builtin_replay(monkeypatch):
    """Marked server builtins without a native part must be skipped, not replayed as a fake functionCall."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "user", "content": "search please"},
                _assistant_call("web_search", '{"_server_tool": true, "query": "x"}', id = "call_s"),
                {
                    "role": "tool",
                    "tool_call_id": "call_s",
                    "content": "[search result]",
                },
                {"role": "user", "content": "again"},
            ],
            "max_tokens": 64,
            "stream": True,
        }
    )
    built = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    captured = _capture_body(monkeypatch, messages = built)
    contents = captured["body"].get("contents") or []
    for entry in contents:
        for part in entry.get("parts", []):
            fc = part.get("functionCall")
            if isinstance(fc, dict):
                assert fc.get("name") != "web_search", contents


def test_chat_message_extra_content_round_trips_through_validation():
    """ChatMessage must declare extra_content; Pydantic otherwise drops it during validation."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "hello"},
                    ],
                    "extra_content": {
                        "google": {"thought_signature": "SIG-TEXT"},
                    },
                },
                {"role": "user", "content": "again"},
            ],
            "max_tokens": 64,
            "stream": True,
        }
    )
    assistant_msg = req.messages[1]
    assert assistant_msg.extra_content == {"google": {"thought_signature": "SIG-TEXT"}}
    built = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    assistant_out = built[1]
    assert assistant_out["extra_content"] == {"google": {"thought_signature": "SIG-TEXT"}}
    # thought_signature is Gemini-only; other providers must not get extra_content.
    built_openai = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
    )
    assert "extra_content" not in built_openai[1], built_openai[1]
    # Custom Gemini OAI-compat gateways go through /chat/completions, so no extra_content.
    built_custom = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://litellm.example/v1",
    )
    assert "extra_content" not in built_custom[1], built_custom[1]


def test_metadata_only_gemini_assistant_turn_survives_external_message_build():
    """Signed thought-only Gemini turns must survive into the next native request."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "user", "content": "think silently"},
                {
                    "role": "assistant",
                    "content": "",
                    "extra_content": {
                        "google": {
                            "thought_parts": [
                                {"text": "private summary", "thought_signature": "SIG-ONLY"}
                            ]
                        }
                    },
                },
                {"role": "user", "content": "continue"},
            ],
            "max_tokens": 64,
            "stream": True,
        }
    )

    built = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    assert built[1] == {
        "role": "assistant",
        "content": "",
        "extra_content": {
            "google": {
                "thought_parts": [{"text": "private summary", "thought_signature": "SIG-ONLY"}]
            }
        },
    }

    built_openai = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
    )
    assert [message["role"] for message in built_openai] == ["user", "user"]


def test_parallel_tool_results_group_into_one_user_block(monkeypatch):
    """Consecutive role=tool messages merge into one user block, not separate user turns."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {"role": "user", "content": "compute"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"x":1}'},
                    },
                    {
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "mul", "arguments": '{"x":2}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_a",
                "name": "add",
                "content": "2",
            },
            {
                "role": "tool",
                "tool_call_id": "call_b",
                "name": "mul",
                "content": "4",
            },
        ],
    )
    contents = captured["body"]["contents"]
    tool_result_users = [
        c
        for c in contents
        if c.get("role") == "user"
        and all(isinstance(p, dict) and "functionResponse" in p for p in (c.get("parts") or []))
    ]
    assert len(tool_result_users) == 1, contents
    fr_parts = tool_result_users[0]["parts"]
    assert len(fr_parts) == 2, fr_parts
    names = [p["functionResponse"]["name"] for p in fr_parts]
    assert names == ["add", "mul"], names


def test_function_schema_nullable_type_array_flattens(monkeypatch):
    """Gemini rejects union type arrays, so a type list with null must flatten to type plus nullable."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(
            name = "lookup",
            parameters = {
                "type": "object",
                "properties": {
                    "city": {"type": ["string", "null"]},
                    "score": {"type": ["number", "null"]},
                },
            },
        ),
    )
    decls = _function_declarations(captured)
    params = decls[0]["parameters"]["properties"]
    assert params["city"]["type"] == "string"
    assert params["city"]["nullable"] is True
    assert params["score"]["type"] == "number"
    assert params["score"]["nullable"] is True


def test_image_picker_model_with_search_off_pill_strips_text_tools(monkeypatch):
    """Legacy image model ids reject googleSearch and thinkingConfig even with the Images pill off."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["web_search"],
        reasoning_effort = "high",
    )
    body = captured["body"]
    assert "tools" not in body, body.get("tools")
    assert "thinkingConfig" not in body.get("generationConfig", {}), body["generationConfig"]


def test_image_models_drop_function_declarations(monkeypatch):
    """Image-mode requests cannot mix tools with responseModalities, so
    user-supplied function declarations must be dropped."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation"],
        tools = _tools(name = "noop", parameters = {"type": "object"}),
    )
    assert captured["body"].get("tools") is None
    assert captured["body"]["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


def test_safe_fetch_image_rejects_malformed_bracketed_url():
    """Round 17: bracketed IPv6 garbage like `https://[bad/x.png` makes
    urlparse raise ValueError. The fetch helper must catch it and drop the
    image rather than crashing the request mid-build."""
    res = _drive(ep_mod._safe_fetch_image_for_gemini("https://[bad/x.png", "image/png"))
    assert res is None


def test_safe_fetch_image_pins_validated_ip_no_hostname_in_request(monkeypatch):
    """Image fetch pins the validated IP in the URL; re-resolving the hostname would allow DNS rebinding."""
    import socket

    captured: dict = {"requests": []}

    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        captured.setdefault("dns", []).append(host)
        if host == "cdn.example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("8.8.8.8", 0),
                )
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class _StubResp:
        status = 200
        headers = {"content-type": "image/png", "content-length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        _body = io.BytesIO(b"PNG")

        def read(self, n = -1):
            return self._body.read(n)

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            captured["requests"].append(
                {
                    "url": req.full_url,
                    "host_header": req.get_header("Host"),
                }
            )
            return _StubResp()

    monkeypatch.setattr("urllib.request.build_opener", lambda *_args, **_kw: _StubOpener())

    res = _drive(ep_mod._safe_fetch_image_for_gemini("https://cdn.example.com/x.png", "image/png"))
    assert res is not None
    assert res[0] == "image/png"
    # Must connect to the pinned IP, not re-resolve the hostname (DNS rebinding).
    assert any("8.8.8.8" in r["url"] for r in captured["requests"]), captured
    assert all("cdn.example.com" not in r["url"] for r in captured["requests"]), captured
    # Host header keeps the hostname for vhost/SNI.
    assert captured["requests"][0]["host_header"] == "cdn.example.com"


@pytest.mark.parametrize(
    "configured,bypassed,proxied",
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_safe_fetch_image_carries_the_addresses_only_on_a_direct_request(
    monkeypatch, configured, bypassed, proxied
):
    """The URL pins the first validated address and all of them reach the connection,
    where the fallback happens; a proxied request carries none. Routing is decided on
    the hostname, since the pinned URL's IP matches no NO_PROXY entry."""
    import socket
    import urllib.error
    import urllib.request

    from core.inference import tools as tools_mod

    addresses = ("2606:4700::1", "104.16.0.1")
    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "cdn.example.com":
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 0, "", (addresses[0], 0, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", (addresses[1], 0)),
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    captured: dict = {}

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            captured["url"] = req.full_url
            raise urllib.error.URLError(OSError(101, "Network is unreachable"))

    def fake_build_opener(*handlers, **_kw):
        captured["handlers"] = handlers
        return _StubOpener()

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    proxies = {"https": "http://proxy.corp:3128"} if configured else {}
    monkeypatch.setattr(urllib.request, "getproxies", lambda: proxies)
    # Bracketed host is the pinned IP: NO_PROXY matching it but not the hostname splits urllib's decision.
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: bypassed or host[0] == "[")
    monkeypatch.setattr("urllib.request.build_opener", fake_build_opener)

    _drive(ep_mod._safe_fetch_image_for_gemini("https://cdn.example.com/x.png", "image/png"))

    assert captured["url"] == f"https://[{addresses[0]}]/x.png"
    https = next(h for h in captured["handlers"] if isinstance(h, tools_mod._SNIHTTPSHandler))
    assert https._addresses == (() if proxied else addresses)
    opted_out = any(
        isinstance(h, urllib.request.ProxyHandler) and not h.proxies for h in captured["handlers"]
    )
    assert opted_out is not proxied


def test_safe_fetch_image_redirect_to_private_host_rejected(monkeypatch):
    """Each redirect hop is re-validated, so a public hop redirecting internally is dropped."""
    import socket
    import urllib.error

    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "cdn.example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("1.1.1.1", 0),
                )
            ]
        if host == "internal.bad":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("10.0.0.5", 0),
                )
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            raise urllib.error.HTTPError(
                req.full_url,
                302,
                "Found",
                {"Location": "https://internal.bad/secret.png"},
                None,
            )

    monkeypatch.setattr("urllib.request.build_opener", lambda *_args, **_kw: _StubOpener())

    res = _drive(ep_mod._safe_fetch_image_for_gemini("https://cdn.example.com/x.png", "image/png"))
    assert res is None


def test_files_api_substring_url_not_misclassified_as_filedata(monkeypatch):
    """A CDN URL that merely contains the Files API host text must go through safe fetch, not fileData."""
    captured_outbound: dict = {}
    fetch_calls: list[str] = []

    async def fake_fetch(
        url,
        fallback_mime,
        max_bytes = None,
    ):
        fetch_calls.append(url)
        return "image/png", base64.b64encode(b"DATA").decode("ascii")

    monkeypatch.setattr(ep_mod, "_safe_fetch_image_for_gemini", fake_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        captured_outbound["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _gemini_sse(
                [_event([{"text": "ok"}], usage = {"promptTokenCount": 1, "candidatesTokenCount": 1})]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        async for _ in client.stream_chat_completion(
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://evil.example/path/generativelanguage.googleapis.com/v1beta/files/abc.png",
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://cdn.example.com/youtube.com/cat.png",
                            },
                        },
                    ],
                }
            ],
            model = "gemini-2.5-flash",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())

    parts = captured_outbound["body"]["contents"][-1]["parts"]
    assert not any("fileData" in p for p in parts), parts
    inline_count = sum(1 for p in parts if "inlineData" in p)
    assert inline_count == 2, parts
    assert len(fetch_calls) == 2, fetch_calls


def test_function_schema_anyof_null_variant_flattens_to_nullable(monkeypatch):
    """Gemini rejects type null inside anyOf; a singleton-plus-null union must collapse to nullable true."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(
            name = "lookup",
            parameters = {
                "type": "object",
                "properties": {
                    "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                },
            },
        ),
    )
    decls = _function_declarations(captured)
    params = decls[0]["parameters"]["properties"]
    assert params["label"]["type"] == "string"
    assert params["label"]["nullable"] is True
    assert "anyOf" not in params["label"]
    assert params["count"]["type"] == "integer"
    assert params["count"]["nullable"] is True


def test_legacy_gemini3_pro_medium_coerced_to_high(monkeypatch):
    """Legacy Gemini 3 Pro accepted only low/high, so stale medium state must map to high."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3-pro-preview",
        reasoning_effort = "medium",
    )
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "high",
        "includeThoughts": True,
    }


def test_gemini_3_1_pro_medium_passes_through(monkeypatch):
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.1-pro-preview",
        reasoning_effort = "medium",
    )
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "medium",
        "includeThoughts": True,
    }


def test_tool_calls_extra_content_stripped_for_non_native_gemini():
    """Strip Gemini thought signatures because non-native providers reject `extra_content`."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    payload = {
        "model": "gpt-5.5",
        "messages": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                        "extra_content": {
                            "google": {"thought_signature": "SIG"},
                        },
                    }
                ],
            }
        ],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)

    for provider_type, base_url in [
        ("openai", None),
        ("gemini", "https://litellm.example/v1"),
    ]:
        result = _build_external_messages(
            req.messages,
            supports_vision = True,
            provider_type = provider_type,
            base_url = base_url,
        )
        assert len(result) == 1
        tc = result[0]["tool_calls"][0]
        assert "extra_content" not in tc, (provider_type, tc)

    result_native = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    tc_native = result_native[0]["tool_calls"][0]
    assert tc_native["extra_content"]["google"]["thought_signature"] == "SIG"


def test_user_function_named_with_server_tool_arg_not_dropped(monkeypatch):
    """A user function is dropped for a _server_tool argument only when its name is also a builtin name."""
    items = _capture_responses_input(
        monkeypatch,
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_user",
                        "type": "function",
                        "function": {
                            "name": "user_function",
                            "arguments": json.dumps({"_server_tool": True, "q": "x"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "result",
                "tool_call_id": "call_user",
                "name": "user_function",
            },
            {"role": "user", "content": "continue"},
        ],
    )
    fn_calls = [i for i in items if i.get("type") == "function_call"]
    fn_outs = [i for i in items if i.get("type") == "function_call_output"]
    assert any(c.get("name") == "user_function" for c in fn_calls), items
    assert len(fn_outs) == 1, items


def test_builtin_named_with_server_tool_marker_dropped(monkeypatch):
    """Builtins tagged _server_tool, like web_search, are still filtered from outbound history."""
    items = _capture_responses_input(
        monkeypatch,
        [
            {"role": "user", "content": "search please"},
            _assistant_call(
                "web_search", json.dumps({"_server_tool": True, "query": "x"}), id = "call_b"
            ),
            {"role": "user", "content": "continue"},
        ],
    )
    fn_calls = [i for i in items if i.get("type") == "function_call"]
    assert all(c.get("name") != "web_search" for c in fn_calls), items


def test_gemini_tool_choice_none_disables_hosted_builtins(monkeypatch):
    """tool_choice none must also drop hosted Google Search and code execution from the Gemini body."""
    captured = _capture_body(
        monkeypatch,
        enabled_tools = ["web_search", "code_execution"],
        tool_choice = "none",
    )
    assert captured["body"].get("tools") is None, captured["body"]


def test_gemini_tool_choice_none_disables_function_declarations(monkeypatch):
    """Round 18: `tool_choice="none"` must drop user function declarations as
    well as hosted builtins from the Gemini body."""
    captured = _capture_body(
        monkeypatch,
        tool_choice = "none",
        tools = _tools(name = "lookup", parameters = {"type": "object"}),
    )
    assert captured["body"].get("tools") is None, captured["body"]


def test_schema_anyof_multitype_with_null_keeps_anyof_and_nullable(monkeypatch):
    """Round 18: multi-branch unions with null (e.g. `Union[str, int, None]`)
    must keep the slim anyOf without the null branch and add `nullable: true`;
    Gemini rejects `{"type":"null"}` inside anyOf."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(
            name = "lookup",
            parameters = {
                "type": "object",
                "properties": {
                    "either": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}
                },
            },
        ),
    )
    decls = _function_declarations(captured)
    either = decls[0]["parameters"]["properties"]["either"]
    assert either.get("nullable") is True
    inner = either.get("anyOf")
    assert isinstance(inner, list) and len(inner) == 2, either
    assert all(not (isinstance(b, dict) and b.get("type") == "null") for b in inner), inner


def test_safe_fetch_image_redirect_malformed_url_no_crash(monkeypatch):
    """A malformed bracketed-IPv6 redirect Location must make the helper return None, not let a
    urlparse ValueError abort the chat stream."""
    import socket
    import urllib.error

    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "cdn.example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("1.1.1.1", 0),
                )
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            raise urllib.error.HTTPError(
                req.full_url,
                302,
                "Found",
                {"Location": "https://[bad/x.png"},
                None,
            )

    monkeypatch.setattr("urllib.request.build_opener", lambda *_args, **_kw: _StubOpener())

    res = _drive(ep_mod._safe_fetch_image_for_gemini("https://cdn.example.com/x.png", "image/png"))
    assert res is None


def test_safe_fetch_image_malformed_port_no_crash():
    """Round 18: a URL with a non-numeric port (`https://h:bad/x.png`) must
    not raise; urlparse's port property lazily ValueErrors."""
    res = _drive(ep_mod._safe_fetch_image_for_gemini("https://example.com:bad/x.png", "image/png"))
    assert res is None


def test_safe_fetch_image_missing_content_type_uses_fallback(monkeypatch):
    """An image response without Content-Type must use the URL-extension fallback MIME, not be dropped."""
    import socket

    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "cdn.example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("1.1.1.1", 0),
                )
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class _StubResp:
        status = 200
        headers = {"content-length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        _body = io.BytesIO(b"PNG")

        def read(self, n = -1):
            return self._body.read(n)

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            return _StubResp()

    monkeypatch.setattr("urllib.request.build_opener", lambda *_args, **_kw: _StubOpener())

    res = _drive(
        ep_mod._safe_fetch_image_for_gemini("https://cdn.example.com/cat.png", "image/png")
    )
    assert res is not None
    assert res[0] == "image/png"


def test_anthropic_translates_openai_tool_calls_into_tool_use_blocks(monkeypatch):
    """OpenAI tool_calls must become tool_use blocks and role=tool replies become tool_result blocks."""
    captured: dict = {"messages": None}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured["messages"] = body.get("messages")
        return httpx.Response(
            200,
            content = b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "anthropic",
            base_url = "https://api.anthropic.com",
            api_key = "sk-ant-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [
                {"role": "user", "content": "look up X"},
                _assistant_call("lookup", '{"q":"x"}', id = "call_a", content = "let me check"),
                {
                    "role": "tool",
                    "content": "result_text",
                    "tool_call_id": "call_a",
                    "name": "lookup",
                },
                {"role": "user", "content": "summarise"},
            ],
            model = "claude-sonnet-4-5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())

    msgs = captured["messages"] or []
    assert all("tool_calls" not in m for m in msgs), msgs
    asst = [m for m in msgs if m.get("role") == "assistant"]
    assert asst and isinstance(asst[0]["content"], list), asst
    tool_uses = [b for b in asst[0]["content"] if b.get("type") == "tool_use"]
    assert len(tool_uses) == 1, asst[0]
    assert tool_uses[0]["name"] == "lookup"
    assert tool_uses[0]["input"] == {"q": "x"}
    tool_results: list[dict] = []
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            tool_results.extend(b for b in m["content"] if b.get("type") == "tool_result")
    assert any(
        tr.get("tool_use_id") == "call_a" and tr.get("content") == "result_text"
        for tr in tool_results
    ), msgs


def test_unmarked_user_web_search_function_survives_serialization():
    """Unmarked user web_search function survives; only _server_tool-marked builtin cards are dropped."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    payload = {
        "model": "gpt-5.5",
        "messages": [_assistant_call("web_search", '{"query": "x"}', id = "call_user")],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    result = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
        base_url = None,
    )
    assert len(result) == 1, result
    tcs = result[0].get("tool_calls") or []
    assert len(tcs) == 1, result
    assert tcs[0]["function"]["name"] == "web_search"


def test_marked_server_builtin_dropped_from_build_external_messages():
    """A marked image_generation card must be dropped entirely when forwarded, since an orphan call 400s."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    marked_args = json.dumps({"_server_tool": True, "kind": "image"})
    payload = {
        "model": "gpt-5.5",
        "messages": [_assistant_call("image_generation", marked_args, id = "call_b")],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    # Non-native providers drop marked builtin tool_calls; a message left empty disappears.
    for provider_type, base_url in [
        ("openai", None),
        ("gemini", "https://litellm.example/v1"),
    ]:
        result = _build_external_messages(
            req.messages,
            supports_vision = True,
            provider_type = provider_type,
            base_url = base_url,
        )
        assert result == [] or all(not (m.get("tool_calls") or []) for m in result), (
            provider_type,
            result,
        )

    result_native = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "gemini",
        base_url = "https://generativelanguage.googleapis.com/v1beta",
    )
    assert len(result_native) == 1
    assert result_native[0]["tool_calls"][0]["function"]["name"] == "image_generation"


def test_openai_responses_tool_choice_none_drops_hosted_tools(monkeypatch):
    """Round 18: `tool_choice="none"` must also drop hosted OpenAI Responses
    builtins (web_search, code execution shell, image generation), not just
    user function tools."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b'data: {"type":"response.completed","response":{"output":[],"usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openai",
            base_url = "https://api.openai.com/v1",
            api_key = "sk-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 1.0,
            max_tokens = 16,
            enabled_tools = ["web_search", "code_execution", "image_generation"],
            tool_choice = "none",
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    assert body.get("tools") in (None, []), body


def test_anthropic_tool_choice_none_drops_hosted_tools(monkeypatch):
    """Round 19: tool_choice="none" must opt out of Anthropic hosted builtins
    (web_search, web_fetch, code_execution) like it does for Gemini and OpenAI
    Responses."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "anthropic",
            base_url = "https://api.anthropic.com",
            api_key = "sk-ant-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "claude-sonnet-4-5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search", "web_fetch", "code_execution"],
            tool_choice = "none",
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    assert body.get("tools") in (None, []), body


def test_openrouter_tool_choice_none_drops_web_plugin(monkeypatch):
    """Round 19: tool_choice="none" must drop the OpenRouter web plugin so a
    request that opted out of tool use doesn't still trigger hosted web
    search."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openrouter",
            base_url = "https://openrouter.ai/api/v1",
            api_key = "sk-or-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "openai/gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = "none",
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    assert body.get("plugins") in (None, []), body


def test_kimi_tool_choice_none_skips_web_search_helper(monkeypatch):
    """Round 19: when tool_choice="none" plus enabled_tools=["web_search"] on
    Kimi, the dispatcher must NOT route into `_stream_kimi_web_search`. Falling
    through to the generic OAI-compat path is expected."""
    routed_to_helper = {"called": False}

    real_helper = ExternalProviderClient._stream_kimi_web_search

    async def fake_helper(self, *args, **kwargs):  # noqa: ARG001
        routed_to_helper["called"] = True
        if False:
            yield ""  # pragma: no cover

    monkeypatch.setattr(
        ExternalProviderClient,
        "_stream_kimi_web_search",
        fake_helper,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "kimi",
            base_url = "https://api.moonshot.ai/v1",
            api_key = "sk-kimi-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "kimi-k2.6",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = "none",
        ):
            pass
        await client.close()

    _drive(run())
    assert routed_to_helper["called"] is False

    monkeypatch.setattr(
        ExternalProviderClient,
        "_stream_kimi_web_search",
        real_helper,
    )


def test_user_code_execution_function_not_dropped():
    """Round 19: a user-declared function literally named `code_execution` with
    normal `code` arguments must survive `_build_external_messages` -- round
    17's shape heuristic dropped it, breaking function-calling round-trips."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    payload = {
        "model": "gpt-5.5",
        "messages": [_assistant_call("code_execution", '{"code": "print(1)"}', id = "call_user")],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    result = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
        base_url = None,
    )
    assert len(result) == 1, result
    tcs = result[0].get("tool_calls") or []
    assert len(tcs) == 1, result
    assert tcs[0]["function"]["name"] == "code_execution"


def test_native_part_code_execution_treated_as_server_side():
    """Cards with args.google.native_part and no _server_tool marker are synthetic and must be dropped."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    args_with_native_part = json.dumps(
        {
            "google": {
                "native_part": {
                    "executableCode": {
                        "language": "PYTHON",
                        "code": "print(1)",
                    }
                }
            }
        }
    )
    payload = {
        "model": "gpt-5.5",
        "messages": [_assistant_call("code_execution", args_with_native_part, id = "call_x")],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    result = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
        base_url = None,
    )
    assert result == [] or all(not (m.get("tool_calls") or []) for m in result), result


def test_remote_image_fetch_attempt_cap_includes_failures(monkeypatch):
    """The per-request image fetch cap must count ATTEMPTS, not just successes, or 100 failing URLs
    each run up to the 15s timeout."""
    fetch_calls: list[str] = []

    async def fake_fetch(
        url,
        fallback_mime,
        max_bytes = None,
    ):
        fetch_calls.append(url)
        return None

    monkeypatch.setattr(ep_mod, "_safe_fetch_image_for_gemini", fake_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = _gemini_sse(
                [_event([{"text": "ok"}], usage = {"promptTokenCount": 1, "candidatesTokenCount": 1})]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        image_parts = [
            {
                "type": "image_url",
                "image_url": {"url": f"https://cdn.example.com/img{idx}.png"},
            }
            for idx in range(20)
        ]
        async for _ in client.stream_chat_completion(
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        *image_parts,
                    ],
                }
            ],
            model = "gemini-2.5-flash",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())
    assert len(fetch_calls) <= 8, len(fetch_calls)


def test_orphan_function_call_output_dropped_when_call_skipped(monkeypatch):
    """Round 19: when a marked server-side builtin `function_call` is dropped
    from OpenAI Responses input items, the matching role=tool follow-up must
    also be dropped to avoid an orphan `function_call_output`."""
    items = _capture_responses_input(
        monkeypatch,
        [
            {"role": "user", "content": "search please"},
            _assistant_call(
                "web_search", json.dumps({"_server_tool": True, "query": "x"}), id = "call_b"
            ),
            {
                "role": "tool",
                "content": "result_text",
                "tool_call_id": "call_b",
                "name": "web_search",
            },
            {"role": "user", "content": "continue"},
        ],
    )
    fn_calls = [i for i in items if i.get("type") == "function_call"]
    fn_outs = [i for i in items if i.get("type") == "function_call_output"]
    assert all(c.get("call_id") != "call_b" for c in fn_calls), items
    assert all(o.get("call_id") != "call_b" for o in fn_outs), items


def test_schema_multitype_union_with_null_preserves_anyof(monkeypatch):
    """A type list with string, integer and null must become anyOf of both plus nullable, not one branch."""
    captured = _capture_body(
        monkeypatch,
        tools = _tools(
            name = "lookup",
            parameters = {
                "type": "object",
                "properties": {"either": {"type": ["string", "integer", "null"]}},
            },
        ),
    )
    decls = _function_declarations(captured)
    either = decls[0]["parameters"]["properties"]["either"]
    assert either.get("nullable") is True
    inner = either.get("anyOf")
    assert isinstance(inner, list) and len(inner) == 2, either
    types = sorted(b.get("type") for b in inner if isinstance(b, dict) and b.get("type"))
    assert types == ["integer", "string"], inner


def test_invalid_gemini_model_rejected_before_image_fetch(monkeypatch):
    """Round 19: invalid Gemini model IDs are rejected at the top of
    `_stream_gemini`, BEFORE any user-controlled remote image fetch runs."""
    fetch_calls: list[str] = []

    async def fake_fetch(
        url,
        fallback_mime,
        max_bytes = None,
    ):
        fetch_calls.append(url)
        return None

    monkeypatch.setattr(ep_mod, "_safe_fetch_image_for_gemini", fake_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = b"",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        async for _ in client.stream_chat_completion(
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://cdn.example.com/x.png"},
                        },
                    ],
                }
            ],
            model = "../cachedContents/leak",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())
    assert fetch_calls == [], fetch_calls


def test_empty_assistant_turn_skipped_after_synthetic_tool_calls_dropped():
    """An empty assistant turn left after dropping synthetic builtin calls must be skipped entirely."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    marked_args = json.dumps({"_server_tool": True, "kind": "image"})
    payload = {
        "model": "gpt-5.5",
        "messages": [_assistant_call("image_generation", marked_args, id = "call_b")],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    for provider_type, base_url in [
        ("openai", None),
        ("gemini", "https://litellm.example/v1"),
    ]:
        result = _build_external_messages(
            req.messages,
            supports_vision = True,
            provider_type = provider_type,
            base_url = base_url,
        )
        assert result == [], (provider_type, result)


def test_role_tool_dropped_when_matching_synthetic_call_filtered():
    """Filtered synthetic tool_calls take their role=tool replies with them, leaving no orphan result."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_external_messages

    marked_args = json.dumps({"_server_tool": True, "query": "x"})
    payload = {
        "model": "gpt-5.5",
        "messages": [
            _assistant_call("web_search", marked_args, id = "call_b"),
            {
                "role": "tool",
                "content": "result_text",
                "tool_call_id": "call_b",
                "name": "web_search",
            },
            {"role": "user", "content": "continue"},
        ],
        "stream": True,
    }
    req = ChatCompletionRequest.model_validate(payload)
    result = _build_external_messages(
        req.messages,
        supports_vision = True,
        provider_type = "openai",
        base_url = None,
    )
    roles = [m.get("role") for m in result]
    assert roles == ["user"], result


@pytest.mark.parametrize("error", [{}, {"code": 502, "message": "Network connection lost."}])
def test_openrouter_hosted_web_search_closes_before_provider_error(monkeypatch, error):
    content = _gemini_sse([{"error": None}, {"error": error}]) + b"data: [DONE]\n\n"
    _mock_http(monkeypatch, lambda _request: httpx.Response(200, content = content))

    async def run():
        client = ExternalProviderClient(
            provider_type = "openrouter",
            base_url = "https://openrouter.ai/api/v1",
            api_key = "sk-or-test",
        )
        return [
            json.loads(line[6:])
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "openai/gpt-5.5",
                enabled_tools = ["web_search"],
            )
            if line.startswith("data: {")
        ]

    start, null_error, end, failure = _drive(run())
    assert start["_toolEvent"]["type"] == "tool_start"
    assert null_error == {"error": None}
    assert end["_toolEvent"]["type"] == "tool_end"
    assert end["_toolEvent"]["tool_call_id"] == start["_toolEvent"]["tool_call_id"]
    assert "interrupted" in end["_toolEvent"]["result"]
    assert failure == {"error": error}


def test_openrouter_no_synthetic_web_search_event_on_tool_choice_none(monkeypatch):
    """OpenRouter must not emit synthetic web_search tool_start or tool_end events when tool_choice
    is none, or the UI shows a search that never ran."""
    captured_events: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openrouter",
            base_url = "https://openrouter.ai/api/v1",
            api_key = "sk-or-test",
        )
        async for line in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "openai/gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = "none",
        ):
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            # Synthetic tool events are a top-level _toolEvent, not inside delta; read both shapes.
            evt = obj.get("_toolEvent")
            if isinstance(evt, dict):
                captured_events.append(evt)
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                nested = delta.get("_toolEvent") if isinstance(delta, dict) else None
                if isinstance(nested, dict):
                    captured_events.append(nested)
        await client.close()

    _drive(run())
    assert all(e.get("tool_name") != "web_search" for e in captured_events), captured_events


def test_anthropic_role_tool_list_content_translates_to_tool_result(monkeypatch):
    """Role=tool list content must become an Anthropic tool_result block, never a role=tool message."""
    captured: dict = {"messages": None}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured["messages"] = body.get("messages")
        return httpx.Response(
            200,
            content = b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "anthropic",
            base_url = "https://api.anthropic.com",
            api_key = "sk-ant-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [
                {"role": "user", "content": "look up X"},
                _assistant_call("lookup", '{"q":"x"}', id = "call_a", content = "let me check"),
                {
                    "role": "tool",
                    "content": [{"type": "text", "text": "result_text"}],
                    "tool_call_id": "call_a",
                    "name": "lookup",
                },
                {"role": "user", "content": "summarise"},
            ],
            model = "claude-sonnet-4-5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 64,
        ):
            pass
        await client.close()

    _drive(run())

    msgs = captured["messages"] or []
    assert all(m.get("role") != "tool" for m in msgs), msgs
    tool_results: list[dict] = []
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            tool_results.extend(b for b in m["content"] if b.get("type") == "tool_result")
    assert any(
        tr.get("tool_use_id") == "call_a" and tr.get("content") == "result_text"
        for tr in tool_results
    ), msgs


def test_data_url_non_image_mime_dropped(monkeypatch):
    """Round 20: a `data:text/html;base64,...` image_url must be dropped from
    the Gemini body, not forwarded as `inlineData.mimeType="text/html"` which
    Gemini rejects."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:text/html;base64,PGgxPmhpPC9oMT4=",
                        },
                    },
                ],
            }
        ],
    )
    parts = captured["body"]["contents"][-1]["parts"]
    assert not any("inlineData" in p for p in parts), parts


def test_youtube_filedata_uses_video_mime(monkeypatch):
    """Round 20: YouTube `fileData.fileUri` must declare a video mimeType, not
    `image/jpeg` guessed from the URL path."""
    captured = _capture_body(
        monkeypatch,
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarise"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://www.youtube.com/watch?v=abc",
                        },
                    },
                ],
            }
        ],
    )
    parts = captured["body"]["contents"][-1]["parts"]
    yt = next((p for p in parts if "fileData" in p), None)
    assert yt is not None, parts
    assert yt["fileData"]["mimeType"].startswith("video/"), yt


def test_openai_responses_assistant_text_serialized_before_function_call(monkeypatch):
    """Assistant text is serialized before its function_call, matching response.output order."""
    items = _capture_responses_input(
        monkeypatch,
        [
            {"role": "user", "content": "weather?"},
            _assistant_call("get_weather", "{}", id = "call_w", content = "Let me check that."),
            {
                "role": "tool",
                "content": "sunny",
                "tool_call_id": "call_w",
                "name": "get_weather",
            },
            {"role": "user", "content": "thanks"},
        ],
    )
    types = [i.get("type") or i.get("role") for i in items]
    assert types == ["user", "assistant", "function_call", "function_call_output", "user"], items


def test_gemini_tool_choice_none_disables_image_generation(monkeypatch):
    """tool_choice none must also disable implicit image generation, so no image output is billed."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation"],
        tool_choice = "none",
    )
    body = captured["body"]
    assert body["generationConfig"].get("responseModalities") == ["TEXT"], body


def test_gemini_forced_function_tool_choice_drops_hosted_builtins(monkeypatch):
    """Forced-function tool_choice drops hosted tools too; toolConfig only constrains user functions."""
    captured = _capture_body(
        monkeypatch,
        enabled_tools = ["web_search", "code_execution"],
        tools = _tools(name = "lookup", parameters = {"type": "object"}),
        tool_choice = {
            "type": "function",
            "function": {"name": "lookup"},
        },
    )
    body = captured["body"]
    tool_kinds = [list(t.keys())[0] for t in (body.get("tools") or [])]
    assert "googleSearch" not in tool_kinds, body
    assert "codeExecution" not in tool_kinds, body
    assert "functionDeclarations" in tool_kinds, body


@pytest.mark.parametrize(
    ("enabled_tools", "with_functions", "base_url", "expect_flag"),
    [
        (["code_execution"], True, _GEMINI_API, True),
        (["web_search"], True, _GEMINI_API, True),
        (["code_execution"], False, _GEMINI_API, False),
        ([], True, _GEMINI_API, False),
        (["code_execution"], True, "https://aiplatform.googleapis.com/v1/publishers/google", False),
    ],
    ids = ["code+functions", "search+functions", "code-only", "functions-only", "vertex"],
)
def test_gemini_hosted_tools_beside_functions_send_server_side_invocations(
    monkeypatch, enabled_tools, with_functions, base_url, expect_flag
):
    """The Gemini API 400s on hosted tools plus functionDeclarations without the flag; Vertex rejects it."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-3.5-flash",
        enabled_tools = enabled_tools,
        tools = _tools(name = "search_knowledge_base", parameters = {"type": "object"})
        if with_functions
        else None,
        tool_choice = "auto" if with_functions else None,
        base_url = base_url,
    )
    body = captured["body"]
    tool_config = body.get("toolConfig") or {}
    assert tool_config.get("includeServerSideToolInvocations", False) is expect_flag, body
    if with_functions:
        assert tool_config["functionCallingConfig"] == {"mode": "AUTO"}, body


def test_studio_loop_keeps_gemini_code_output_beside_a_signed_preamble(monkeypatch):
    """The signed preamble's native text replaces the turn's content on replay, so the code run must survive that."""
    from core.inference import studio_tool_loop as loop_mod
    from core.inference.external_tool_transport import OAICompatTransport
    from core.inference.studio_tool_loop import (
        ToolLoopPolicy,
        ToolLoopRun,
        stream_with_studio_tools,
    )

    first = [
        {"text": "Computing first.", "thoughtSignature": "SIG-TEXT"},
        {
            "executableCode": {"id": "code_a", "language": "PYTHON", "code": "print(2**61 - 1)"},
            "thoughtSignature": "SIG-CODE",
        },
        {
            "codeExecutionResult": {
                "id": "code_a",
                "outcome": "OUTCOME_OK",
                "output": "2305843009213693951\n",
            }
        },
        {
            "functionCall": {"id": "call_1", "name": "web_search", "args": {"query": "M61"}},
            "thoughtSignature": "SIG-CALL",
        },
    ]
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode("utf-8")))
        parts = first if len(bodies) == 1 else [{"text": "done"}]
        return httpx.Response(
            200, content = _gemini_sse([_event(parts)]), headers = {"content-type": "text/event-stream"}
        )

    _mock_http(monkeypatch, handler)
    monkeypatch.setattr(loop_mod, "execute_tool", lambda name, arguments, **kwargs: "SEARCH-RESULT")
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)

    async def run():
        client = _make_gemini_client()
        transport = OAICompatTransport(
            client, model = "gemini-3.5-flash", enabled_tools = ["code_execution"], stream = True
        )
        async for _ in stream_with_studio_tools(
            transport,
            run = ToolLoopRun(messages = [{"role": "user", "content": "go"}], session_id = "s1"),
            policy = ToolLoopPolicy(
                tools = _tools(name = "web_search", parameters = {"type": "object"}),
                max_calls = 5,
                timeout = 60,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        ):
            pass
        await client.close()

    _drive(run())
    assert len(bodies) == 2, bodies
    assert bodies[1]["toolConfig"]["includeServerSideToolInvocations"] is True, bodies[1]
    model_parts = [c for c in bodies[1]["contents"] if c["role"] == "model"][-1]["parts"]
    assert model_parts[0] == {
        "text": "Computing first.",
        "thoughtSignature": "SIG-TEXT",
    }, model_parts
    replayed_text = "".join(p.get("text", "") for p in model_parts)
    assert (
        "print(2**61 - 1)" in replayed_text and "2305843009213693951" in replayed_text
    ), model_parts
    assert model_parts[-1]["functionCall"]["id"] == "call_1", model_parts
    assert model_parts[-1]["thoughtSignature"] == "SIG-CALL", model_parts


def test_gemini_forced_function_tool_choice_drops_image_generation(monkeypatch):
    """Forced function tool_choice must also disable implicit image_generation on image models."""
    captured = _capture_body(
        monkeypatch,
        model = "gemini-2.5-flash-image",
        enabled_tools = ["image_generation"],
        tool_choice = {
            "type": "function",
            "function": {"name": "lookup"},
        },
        tools = _tools(name = "lookup", parameters = {"type": "object"}),
    )
    body = captured["body"]
    assert body["generationConfig"].get("responseModalities") == ["TEXT"], body


def test_gemini_code_execution_native_part_list_replays_per_part_signatures(monkeypatch):
    """Each native subpart keeps its own thoughtSignature; Gemini 3 rejects a signature on the wrong
    part."""
    history = [
        {"role": "user", "content": "plot 1+1"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {
                        "name": "code_execution",
                        "arguments": "{}",
                    },
                    "extra_content": {
                        "google": {
                            "native_part": {
                                "parts": [
                                    {
                                        "executableCode": {
                                            "id": "code_a",
                                            "language": "PYTHON",
                                            "code": "print(1+1)",
                                        },
                                        "thoughtSignature": "SIG-EXEC",
                                    },
                                    {
                                        "codeExecutionResult": {
                                            "id": "res_a",
                                            "outcome": "OUTCOME_OK",
                                            "output": "2\n",
                                        },
                                    },
                                ],
                            },
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_a",
            "name": "code_execution",
            "content": "2",
        },
        {"role": "user", "content": "next"},
    ]
    captured = _capture_body(monkeypatch, messages = history)
    contents = captured["body"]["contents"]
    assistant_turn = next(c for c in contents if c["role"] == "model")
    parts = assistant_turn["parts"]
    exec_parts = [p for p in parts if "executableCode" in p]
    result_parts = [p for p in parts if "codeExecutionResult" in p]
    assert exec_parts and result_parts, parts
    assert exec_parts[0].get("thoughtSignature") == "SIG-EXEC", exec_parts[0]
    # Unsigned parts must not inherit a neighbour's signature.
    assert "thoughtSignature" not in result_parts[0], result_parts[0]


def test_gemini_code_execution_legacy_merged_signature_only_on_executable(monkeypatch):
    """Legacy merged native_part with one top-level thoughtSignature attaches it only to executableCode."""
    history = [
        {"role": "user", "content": "plot 1+1"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {
                        "name": "code_execution",
                        "arguments": "{}",
                    },
                    "extra_content": {
                        "google": {
                            "native_part": {
                                "executableCode": {
                                    "id": "code_b",
                                    "language": "PYTHON",
                                    "code": "print(1+1)",
                                },
                                "codeExecutionResult": {
                                    "id": "res_b",
                                    "outcome": "OUTCOME_OK",
                                    "output": "2\n",
                                },
                                "thoughtSignature": "LEGACY-SIG",
                            },
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_b",
            "name": "code_execution",
            "content": "2",
        },
        {"role": "user", "content": "next"},
    ]
    captured = _capture_body(monkeypatch, messages = history)
    contents = captured["body"]["contents"]
    assistant_turn = next(c for c in contents if c["role"] == "model")
    exec_parts = [p for p in assistant_turn["parts"] if "executableCode" in p]
    result_parts = [p for p in assistant_turn["parts"] if "codeExecutionResult" in p]
    assert exec_parts[0].get("thoughtSignature") == "LEGACY-SIG", exec_parts[0]
    assert "thoughtSignature" not in result_parts[0], result_parts[0]


def test_gemini_role_tool_list_content_flattens_to_result_text(monkeypatch):
    """Role=tool list content flattens to plain result text inside functionResponse.response.result."""
    history = [
        {"role": "user", "content": "look up"},
        _assistant_call("lookup", json.dumps({"q": "x"})),
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "lookup",
            "content": [{"type": "text", "text": "answer-text"}],
        },
        {"role": "user", "content": "next"},
    ]
    captured = _capture_body(monkeypatch, messages = history)
    contents = captured["body"]["contents"]
    fn_response = None
    for c in contents:
        for p in c.get("parts") or []:
            if isinstance(p, dict) and "functionResponse" in p:
                fn_response = p["functionResponse"]
                break
        if fn_response:
            break
    assert fn_response is not None, contents
    assert fn_response["response"] == {"result": "answer-text"}, fn_response


def test_safe_fetch_image_threads_per_request_byte_budget(monkeypatch):
    """The byte budget reaches the image fetch, so oversize Content-Length is refused early."""
    import socket

    captured: dict = {"reads": 0, "content_length_seen": None}

    original_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, *args, **kwargs):
        if host == "cdn.example.com":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    0,
                    "",
                    ("8.8.8.8", 0),
                )
            ]
        return original_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class _StubResp:
        status = 200
        # Declared 5 MiB vs a 1 MiB remaining budget.
        headers = {
            "content-type": "image/png",
            "content-length": str(5 * 1024 * 1024),
        }

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, _n = None):
            captured["reads"] += 1
            return b"\x00" * (5 * 1024 * 1024)

    class _StubOpener:
        def open(
            self,
            req,
            timeout = None,
        ):
            return _StubResp()

    monkeypatch.setattr("urllib.request.build_opener", lambda *_args, **_kw: _StubOpener())

    res = _drive(
        ep_mod._safe_fetch_image_for_gemini(
            "https://cdn.example.com/big.png",
            "image/png",
            max_bytes = 1 * 1024 * 1024,
        )
    )
    assert res is None
    assert captured["reads"] == 0


def test_openai_chat_delta_type_includes_tool_calls_and_extra_content():
    """OpenAIChatDelta in api.ts must expose tool_calls and extra_content for typed Gemini stream fields."""
    import os

    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    types_path = os.path.join(here, "frontend", "src", "features", "chat", "types", "api.ts")
    with open(types_path, "r", encoding = "utf-8") as f:
        src = f.read()
    assert "tool_calls?: OpenAIToolCallPart[]" in src, src[:200]
    assert "extra_content?: Record<string, unknown>" in src, src[:200]
    assert "boolean | string | null" in src, src[:200]


def test_anthropic_forced_function_tool_choice_drops_hosted_tools(monkeypatch):
    """Forced-function tool_choice must also drop Anthropic hosted web_search, web_fetch and code tools."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "anthropic",
            base_url = "https://api.anthropic.com",
            api_key = "sk-ant-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "claude-sonnet-4-5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search", "web_fetch", "code_execution"],
            tool_choice = {
                "type": "function",
                "function": {"name": "lookup_record"},
            },
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    tools = body.get("tools") or []
    hosted_tool_names = {"web_search", "web_fetch", "code_execution"}
    for tool in tools:
        assert tool.get("name") not in hosted_tool_names, body


def test_openrouter_forced_function_tool_choice_drops_web_plugin(monkeypatch):
    """A forced function tool_choice must also drop the OpenRouter web plugin: no hosted web search."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openrouter",
            base_url = "https://openrouter.ai/api/v1",
            api_key = "sk-or-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "openai/gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = {
                "type": "function",
                "function": {"name": "lookup_record"},
            },
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    assert body.get("plugins") in (None, []), body


def test_kimi_forced_function_tool_choice_skips_web_search_helper(monkeypatch):
    """Forced-function tool_choice on Kimi must not route into the hosted web_search helper."""
    routed_to_helper = {"called": False}

    async def fake_helper(self, *args, **kwargs):  # noqa: ARG001
        routed_to_helper["called"] = True
        if False:
            yield ""  # pragma: no cover

    monkeypatch.setattr(
        ExternalProviderClient,
        "_stream_kimi_web_search",
        fake_helper,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "kimi",
            base_url = "https://api.moonshot.ai/v1",
            api_key = "sk-kimi-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "kimi-k2.6",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = {
                "type": "function",
                "function": {"name": "lookup_record"},
            },
        ):
            pass
        await client.close()

    _drive(run())
    assert not routed_to_helper["called"]


def test_openai_responses_forced_function_tool_choice_drops_hosted_tools(monkeypatch):
    """Forced-function tool_choice on Responses drops hosted builtins but keeps user function tools."""
    captured: dict = {"body": None}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = b"event: response.completed\ndata: {}\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openai",
            base_url = "https://api.openai.com/v1",
            api_key = "sk-openai-test",
        )
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search", "code_execution", "image_generation"],
            tools = _tools(name = "lookup_record", parameters = {"type": "object", "properties": {}}),
            tool_choice = {
                "type": "function",
                "function": {"name": "lookup_record"},
            },
        ):
            pass
        await client.close()

    _drive(run())
    body = captured["body"] or {}
    tools = body.get("tools") or []
    hosted_types = {"web_search", "shell", "image_generation"}
    hosted_seen = {t.get("type") for t in tools if isinstance(t, dict)}
    assert not (hosted_seen & hosted_types), body
    user_function_seen = any(isinstance(t, dict) and t.get("type") == "function" for t in tools)
    assert user_function_seen, body
    # Responses API shape: {type: function, name}.
    tc = body.get("tool_choice")
    assert isinstance(tc, dict) and tc.get("type") == "function", body
    assert tc.get("name") == "lookup_record", body


def test_strip_provider_synthetic_tool_history_drops_text_only_extra_content():
    """Gemini-only extra_content on a text reply is stripped before a local llama-server sees it."""
    from routes.inference import _strip_provider_synthetic_tool_history

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "Hello!",
            "extra_content": {"google": {"thought_signature": "SIG_ABC"}},
        },
        {"role": "user", "content": "now in pirate voice"},
    ]
    out = _strip_provider_synthetic_tool_history(messages)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assistant = out[1]
    assert "extra_content" not in assistant, assistant
    assert assistant["content"] == "Hello!"


def test_validate_and_resolve_host_blocks_shared_address_space():
    """CGNAT 100.64.0.0/10 is not is_private nor is_global; the SSRF gate must check not is_global."""
    import socket as _socket
    from core.inference import tools as _tools

    orig_getaddrinfo = _socket.getaddrinfo

    def fake_getaddrinfo(hostname, port, *args, **kwargs):
        if hostname == "shared.example":
            return [
                (
                    _socket.AF_INET,
                    _socket.SOCK_STREAM,
                    0,
                    "",
                    ("100.64.0.1", port),
                ),
            ]
        return orig_getaddrinfo(hostname, port, *args, **kwargs)

    _socket.getaddrinfo = fake_getaddrinfo
    try:
        ok, reason, _ip = _tools._validate_and_resolve_host("shared.example", 443)
    finally:
        _socket.getaddrinfo = orig_getaddrinfo
    assert ok is False, (ok, reason)
    assert "non-public" in reason.lower() or "100.64.0.1" in reason


def test_gemini_custom_oai_compat_base_skips_native_allowlist():
    """Custom OAI-compatible Gemini bases skip the native allowlist, so proxy-prefixed model IDs survive."""
    import asyncio as _asyncio

    from routes import providers as _providers
    from routes.providers import (
        ProviderModelsRequest,
        list_provider_models,
    )

    captured: dict = {"base": None}

    class _FakeClient:
        def __init__(self, *, base_url, **kwargs):
            captured["base"] = base_url

        async def list_models(self):
            return [
                {"id": "google/gemini-2.5-flash"},
                {"id": "my-team/gemini"},
                {"id": "gemini-2.5-flash"},
            ]

        async def close(self):
            return None

    orig = _providers.ExternalProviderClient
    _providers.ExternalProviderClient = _FakeClient
    try:
        req = ProviderModelsRequest(
            provider_type = "gemini",
            base_url = "https://litellm.example/v1",
        )
        result = _asyncio.run(
            list_provider_models(req, _current_subject = "unsloth", via_api_key = False)
        )
    finally:
        _providers.ExternalProviderClient = orig
    ids = {m.id for m in result}
    assert "google/gemini-2.5-flash" in ids, ids
    assert "my-team/gemini" in ids, ids
    assert "gemini-2.5-flash" in ids, ids


def test_strip_provider_synthetic_tool_history_drops_synthetic_only():
    """Synthetic builtin tool history is stripped before llama-server; real user-function calls are kept."""
    from routes.inference import _strip_provider_synthetic_tool_history

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "let me run it",
            "tool_calls": [
                {
                    "id": "synth_ce_1",
                    "type": "function",
                    "function": {
                        "name": "code_execution",
                        "arguments": json.dumps(
                            {
                                "_server_tool": True,
                                "google": {"native_part": {"parts": []}},
                            }
                        ),
                    },
                    "extra_content": {"google": {"thought_signature": "abc"}},
                },
                {
                    "id": "real_lookup",
                    "type": "function",
                    "function": {
                        "name": "lookup_user",
                        "arguments": json.dumps({"id": 42}),
                    },
                },
            ],
            "extra_content": {"google": {"thought_signature": "msglevel"}},
        },
        {
            "role": "tool",
            "tool_call_id": "synth_ce_1",
            "content": "Gemini-only result text",
        },
        {
            "role": "tool",
            "tool_call_id": "real_lookup",
            "content": '{"name": "alice"}',
        },
    ]
    out = _strip_provider_synthetic_tool_history(messages)
    assistant = next(m for m in out if m.get("role") == "assistant")
    tcs = assistant["tool_calls"]
    assert len(tcs) == 1, tcs
    assert tcs[0]["id"] == "real_lookup"
    assert "extra_content" not in tcs[0]
    assert "extra_content" not in assistant
    tool_msgs = [m for m in out if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "real_lookup"


def test_strip_provider_synthetic_tool_history_drops_empty_assistant():
    """Drop an all-synthetic tool turn with no content: llama-server rejects empty assistant messages."""
    from routes.inference import _strip_provider_synthetic_tool_history

    messages = [
        {"role": "user", "content": "draw a sloth"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "synth_imggen",
                    "type": "function",
                    "function": {
                        "name": "image_generation",
                        "arguments": json.dumps(
                            {
                                "google": {
                                    "native_part": {
                                        "parts": [
                                            {
                                                "inlineData": {
                                                    "mimeType": "image/png",
                                                    "data": "Zm9v",
                                                }
                                            }
                                        ]
                                    }
                                }
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "synth_imggen", "content": "(image)"},
        {"role": "user", "content": "now try in pirate voice"},
    ]
    out = _strip_provider_synthetic_tool_history(messages)
    roles = [m.get("role") for m in out]
    assert roles == ["user", "user"], out


def test_openrouter_no_synthetic_web_search_event_on_forced_function_tool_choice(monkeypatch):
    """Forced-function tool_choice on OpenRouter emits no synthetic web_search card, since no plugin ran."""
    captured_events: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = (b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n' b"data: [DONE]\n\n"),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openrouter",
            base_url = "https://openrouter.ai/api/v1",
            api_key = "sk-or-test",
        )
        async for line in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "openai/gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = 16,
            enabled_tools = ["web_search"],
            tool_choice = {
                "type": "function",
                "function": {"name": "lookup_record"},
            },
        ):
            payload = line.strip().removeprefix("data: ")
            if payload and payload != "[DONE]":
                try:
                    captured_events.append(json.loads(payload))
                except Exception:
                    pass
        await client.close()

    _drive(run())
    for evt in captured_events:
        for choice in evt.get("choices") or []:
            delta = choice.get("delta") or {}
            extra = delta.get("extra_content") or {}
            tool_event = extra.get("toolEvent") if isinstance(extra, dict) else None
            if isinstance(tool_event, dict):
                assert tool_event.get("tool_name") != "web_search", evt


@pytest.mark.parametrize(
    "model",
    (
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-pro-latest",
    ),
)
def test_gemini_3_family_uses_thinking_level(monkeypatch, model):
    """Any 3.x minor must take thinkingLevel; an int budget 400s upstream."""
    body = _capture_body(monkeypatch, model = model, enable_thinking = False)["body"]
    thinking = body["generationConfig"]["thinkingConfig"]
    assert "thinkingLevel" in thinking, (model, thinking)
    assert "thinkingBudget" not in thinking, (model, thinking)


@pytest.mark.parametrize("model", ("gemini-2.5-flash", "gemini-2.5-pro"))
def test_gemini_2_5_still_uses_thinking_budget(monkeypatch, model):
    body = _capture_body(monkeypatch, model = model, enable_thinking = False)["body"]
    assert "thinkingBudget" in body["generationConfig"]["thinkingConfig"]


def test_gemini_3_pro_floor_is_low_not_minimal(monkeypatch):
    """Pro has no `minimal` level, so thinking off floors at `low`."""
    body = _capture_body(
        monkeypatch,
        model = "gemini-3.1-pro-preview",
        enable_thinking = False,
    )["body"]
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


def test_gemini_respects_first_token_timeout(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 0.05,
    )

    class StalledStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            await asyncio.sleep(0.5)
            yield _gemini_sse([_event([{"text": "late response"}])])

        async def aclose(self):
            self.closed = True

    stream = StalledStream()

    def handler(request):
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    output = _drive(run())

    assert "late response" not in output
    assert stream.closed


def test_gemini_first_token_timeout_does_not_interrupt_output(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 0.05,
    )

    class HealthyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _gemini_sse([_event([{"text": "first token"}], finish_reason = None)])

            await asyncio.sleep(0.5)

            yield _gemini_sse([_event([{"text": "second token"}])])

        async def aclose(self):
            pass

    def handler(request):
        return httpx.Response(
            200,
            stream = HealthyStream(),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    output = _drive(run())

    assert "first token" in output
    assert "second token" in output
    assert "data: [DONE]" in output


def test_gemini_first_token_timeout_includes_headers(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 0.05,
    )

    cancelled = False

    async def handler(request):
        nonlocal cancelled

        try:
            await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            cancelled = True
            raise

        return httpx.Response(
            200,
            content = _gemini_sse([_event([{"text": "late response"}])]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    output = _drive(run())

    assert cancelled
    assert "late response" not in output
    assert "504" in output


def test_gemini_first_token_timeout_unlimited(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: float("inf"),
    )

    class DelayedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.1)
            yield _gemini_sse([_event([{"text": "delayed response"}])])

        async def aclose(self):
            pass

    def handler(request):
        assert request.extensions["timeout"]["read"] is None

        return httpx.Response(
            200,
            stream = DelayedStream(),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    with first_token_timeout.track_first_token_wait() as wait:
        output = _drive(run())

        assert "delayed response" in output
        assert "data: [DONE]" in output
        assert wait.deadline is None


def test_gemini_first_token_timeout_cancellation_cleanup(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 60.0,
    )

    started = asyncio.Event()

    class StalledStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            started.set()
            await asyncio.Future()
            yield b""

        async def aclose(self):
            self.closed = True

    stream = StalledStream()

    def handler(request):
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()

        async def consume():
            async for _ in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                pass

        try:
            with first_token_timeout.track_first_token_wait() as wait:
                task = asyncio.create_task(consume())

                try:
                    await asyncio.wait_for(started.wait(), timeout = 2)

                    assert wait.active()

                    task.cancel()

                    with pytest.raises(asyncio.CancelledError):
                        await task

                    assert stream.closed
                    assert wait.deadline is None
                finally:
                    if not task.done():
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
        finally:
            await client.close()

    _drive(run())


def test_gemini_first_token_timeout_midstream_stall(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 60.0,
    )

    class StalledStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            yield _gemini_sse([_event([{"text": "first token"}], finish_reason = None)])

            await asyncio.sleep(0.5)

            yield _gemini_sse([_event([{"text": "late token"}])])

        async def aclose(self):
            self.closed = True

    stream = StalledStream()

    def handler(request):
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()

        client._stream_timeout = httpx.Timeout(
            60.0,
            read = 0.05,
        )

        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    output = _drive(run())

    assert "first token" in output
    assert "late token" not in output
    assert "504" in output
    assert stream.closed


def test_gemini_first_token_timeout_error_body(monkeypatch):
    from utils import first_token_timeout

    monkeypatch.setattr(
        first_token_timeout,
        "timeout_seconds",
        lambda: 0.05,
    )

    class StalledErrorStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            await asyncio.sleep(0.5)
            yield b'{"error": {"message": "Unavailable"}}'

        async def aclose(self):
            self.closed = True

    stream = StalledErrorStream()

    def handler(request):
        return httpx.Response(
            503,
            stream = stream,
        )

    _mock_http(monkeypatch, handler)

    async def run():
        client = _make_gemini_client()
        lines = []

        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gemini-2.5-flash",
            ):
                lines.append(line)
        finally:
            await client.close()

        return "\n".join(lines)

    output = _drive(run())

    assert "504" in output
    assert stream.closed


def test_gemini_stream_closes_before_retry(monkeypatch):
    from utils import first_token_timeout

    async def fake_stream(self, *args, **kwargs):
        first_token_timeout.start_first_token_wait(60.0)
        try:
            yield "data: error"
        finally:
            first_token_timeout.finish_first_token_wait()

    monkeypatch.setattr(
        ep_mod.ExternalProviderClient,
        "_stream_gemini",
        fake_stream,
    )

    async def run():
        client = _make_gemini_client()

        try:
            with first_token_timeout.track_first_token_wait() as wait:
                stream = client.stream_chat_completion(
                    messages = [{"role": "user", "content": "hi"}],
                    model = "gemini-2.5-flash",
                )

                try:
                    await anext(stream)
                    assert wait.active()
                finally:
                    await stream.aclose()

                assert wait.deadline is None
        finally:
            await client.close()

    _drive(run())
