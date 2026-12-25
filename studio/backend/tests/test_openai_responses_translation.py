# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for the /v1/responses translation in external_provider: body, SSE and image parts."""

import asyncio
import json

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient


async def run():
    client = _make_client()
    lines = await _collect(
        client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = None,
        )
    )
    await client.close()
    return lines


def _drive(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _collect(agen):
    out = []
    async for line in agen:
        out.append(line)
    return out


def _mock_http_client(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ep_mod, "_http_client", httpx.AsyncClient(transport = transport))


def _make_client() -> ExternalProviderClient:
    return ExternalProviderClient(
        provider_type = "openai",
        base_url = "https://api.openai.com/v1",
        api_key = "sk-test",
    )


def _responses_sse(events: list[dict]) -> bytes:
    """Serialize a list of Responses-API event dicts as an SSE byte stream."""
    chunks: list[str] = []
    for event in events:
        chunks.append(f"event: {event['type']}")
        chunks.append(f"data: {json.dumps(event)}")
        chunks.append("")
    chunks.append("data: [DONE]")
    chunks.append("")
    return ("\n".join(chunks) + "\n").encode("utf-8")


def _capture_responses_body(monkeypatch, model: str, **fields) -> dict:
    """Outbound /v1/responses body, including ChatCompletionRequest's default sampling fields."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "Hi"}],
            model = model,
            temperature = 0.6,
            top_p = 0.95,
            max_tokens = 32,
            enable_thinking = None,
            reasoning_effort = None,
            **fields,
        ):
            pass
        await client.close()

    _drive(run())
    return captured["body"]


def test_a_pinned_function_with_an_invalid_name_adds_no_hosted_tools(monkeypatch):
    """OpenAI refuses the name; dropping the pin instead would offer tools it bills for."""
    body = _capture_responses_body(
        monkeypatch,
        "gpt-5.5",
        tools = [{"type": "function", "function": {"name": "ping"}}],
        tool_choice = {"type": "function", "function": {"name": 123}},
        enabled_tools = ["web_search", "code_execution", "image_generation"],
    )
    no_arguments = {"type": "object", "properties": {}, "additionalProperties": False}
    assert body["tools"] == [{"type": "function", "name": "ping", "parameters": no_arguments}]
    assert body["tool_choice"] == {"type": "function", "name": 123}


def test_responses_request_body_uses_input_and_instructions(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Hi"},
            ],
            model = "gpt-5.5",
            temperature = 0.5,
            top_p = 0.9,
            max_tokens = 512,
            enable_thinking = None,
            reasoning_effort = None,
        ):
            pass
        await client.close()

    _drive(run())

    assert captured["url"] == "https://api.openai.com/v1/responses"
    body = captured["body"]
    assert body["model"] == "gpt-5.5"
    assert body["instructions"] == "You are concise."
    assert body["input"] == [{"role": "user", "content": "Hi"}]
    assert body["max_output_tokens"] == 512
    assert body["stream"] is True
    assert "temperature" not in body
    assert "top_p" not in body
    assert "presence_penalty" not in body
    assert "frequency_penalty" not in body
    assert "top_k" not in body
    assert "messages" not in body


def test_responses_never_forwards_sampling_for_any_openai_family(monkeypatch):
    # Defaults (0.6/0.95) are values the user never chose; reasoning models reject them.
    for model in (
        "gpt-5.6-sol",
        "gpt-5.5",
        "gpt-5",
        "gpt-4.5-preview",
        "gpt-4o",
        "gpt-4.1",
        "gpt-3.5-turbo",
        "o1",
        "o3-mini",
        "o4-mini",
        "codex-mini-latest",
        "chatgpt-4o-latest",
    ):
        body = _capture_responses_body(monkeypatch, model)
        assert "temperature" not in body, (model, body)
        assert "top_p" not in body, (model, body)


def test_responses_sends_extended_cache_retention_only_where_supported(monkeypatch):
    # prompt_cache_retention is only documented for gpt-5 and gpt-4.1; others 400.
    for model in ("gpt-5", "gpt-5.1", "gpt-5.4-mini", "gpt-5.6-sol", "gpt-4.1"):
        body = _capture_responses_body(monkeypatch, model)
        assert body.get("prompt_cache_retention") == "24h", (model, body)

    for model in (
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "gpt-4",
        "gpt-3.5-turbo",
        "o1",
        "o3",
        "o3-mini",
        "o4-mini",
        "chatgpt-4o-latest",
        "codex-mini-latest",
    ):
        body = _capture_responses_body(monkeypatch, model)
        assert "prompt_cache_retention" not in body, (model, body)


def test_responses_rate_limit_in_an_open_stream_stays_named(monkeypatch):
    """Translate reads the name at the end; the tool loop retries the 502."""
    failure = {
        "type": "response.failed",
        "response": {"error": {"code": "rate_limit_exceeded", "message": "Try again in 1.2s."}},
    }
    _mock_http_client(
        monkeypatch, lambda request: httpx.Response(200, content = _responses_sse([failure]))
    )
    line = next(line for line in _drive(run()) if '"error"' in line)
    error = json.loads(line[len("data:") :])["error"]
    assert error["message"] == "Try again in 1.2s. (rate_limit_exceeded)"
    assert error["code"] == "502"


def test_responses_failed_without_details_has_actionable_fallback(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content = _responses_sse(
                [
                    {
                        "type": "response.failed",
                        "response": {
                            "id": "resp_failed_123",
                            "status": "failed",
                            "error": None,
                        },
                    }
                ]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    lines = _drive(run())
    error_line = next(line for line in lines if '"error"' in line)
    error = json.loads(error_line[len("data:") :].strip())["error"]
    assert "Unknown error" not in error["message"]
    assert "resp_failed_123" in error["message"]


def test_responses_translates_image_parts(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAA"},
                        },
                    ],
                }
            ],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = None,
        ):
            pass
        await client.close()

    _drive(run())

    parts = captured["body"]["input"][0]["content"]
    assert parts[0] == {"type": "input_text", "text": "What is this?"}
    assert parts[1] == {"type": "input_image", "image_url": "data:image/png;base64,AAA"}
    assert "max_output_tokens" not in captured["body"]


def test_responses_assistant_list_content_is_sent_as_output_text(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [
                {"role": "user", "content": "Pick a colour."},
                {"role": "assistant", "content": [{"type": "text", "text": "Blue."}, image]},
                {"role": "user", "content": "Check the weather."},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Looking it up."}, image],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
                {"role": "user", "content": "Thanks."},
            ],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = None,
        ):
            pass
        await client.close()

    _drive(run())

    assistant_items = [i for i in captured["body"]["input"] if i.get("role") == "assistant"]
    assert [i["content"] for i in assistant_items] == [
        [{"type": "output_text", "text": "Blue."}],
        [{"type": "output_text", "text": "Looking it up."}],
    ]


def test_responses_sse_translates_to_chat_completions_chunks(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.output_text.delta", "delta": ", world"},
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    lines = _drive(run())

    data_lines = [line for line in lines if line.startswith("data:")]
    payloads = []
    for line in data_lines:
        raw = line[len("data:") :].strip()
        if raw == "[DONE]":
            payloads.append("[DONE]")
        else:
            payloads.append(json.loads(raw))

    assert payloads[0]["choices"][0]["delta"]["content"] == "Hello"
    assert payloads[0]["choices"][0]["finish_reason"] is None
    assert payloads[1]["choices"][0]["delta"]["content"] == ", world"
    assert payloads[2]["choices"][0]["delta"] == {}
    assert payloads[2]["choices"][0]["finish_reason"] == "stop"
    assert payloads[-1] == "[DONE]"


def test_responses_function_call_output_translates_to_delta_tool_calls(monkeypatch):
    """Function calls must surface as delta.tool_calls with finish_reason tool_calls, not stop."""

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        events = [
            {"type": "response.created"},
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_abc",
                    "call_id": "call_xyz",
                    "name": "get_weather",
                    "arguments": '{"city":"SF"}',
                },
            },
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        lines = await _collect(
            client._stream_openai_responses(
                messages = [{"role": "user", "content": "weather?"}],
                model = "gpt-5.5",
                temperature = 0.7,
                top_p = 0.95,
                max_tokens = None,
                enable_thinking = None,
                reasoning_effort = None,
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "options": {"type": "object"},
                                },
                            },
                        },
                    }
                ],
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    payloads = [
        json.loads(line[len("data:") :].strip())
        for line in lines
        if line.startswith("data:") and line[len("data:") :].strip() != "[DONE]"
    ]
    tool_call_deltas = [
        p
        for p in payloads
        if isinstance(p, dict)
        and p.get("choices")
        and p["choices"][0].get("delta", {}).get("tool_calls")
    ]
    assert tool_call_deltas, payloads
    tc = tool_call_deltas[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["id"] == "call_xyz"
    assert tc["function"]["name"] == "get_weather"
    assert tc["function"]["arguments"] == '{"city":"SF"}'
    terminal = next(
        p
        for p in payloads
        if isinstance(p, dict)
        and p.get("choices")
        and p["choices"][0].get("finish_reason") in ("stop", "tool_calls")
    )
    assert terminal["choices"][0]["finish_reason"] == "tool_calls", payloads

    parameters = captured["body"]["tools"][0]["parameters"]
    assert parameters["properties"]["options"]["properties"] == {}


def test_responses_parallel_function_calls_get_distinct_indices(monkeypatch):
    """Parallel function_call items must get distinct delta.tool_calls[].index slots, or index-keyed
    clients merge the second call into the first."""

    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            {"type": "response.created"},
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_a",
                    "call_id": "call_a",
                    "name": "lookup_a",
                    "arguments": "{}",
                },
            },
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "fc_b",
                    "call_id": "call_b",
                    "name": "lookup_b",
                    "arguments": "{}",
                },
            },
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        lines = await _collect(
            client._stream_openai_responses(
                messages = [{"role": "user", "content": "x"}],
                model = "gpt-5.5",
                temperature = 0.7,
                top_p = 0.95,
                max_tokens = None,
                enable_thinking = None,
                reasoning_effort = None,
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_a",
                            "parameters": {"type": "object"},
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_b",
                            "parameters": {"type": "object"},
                        },
                    },
                ],
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    indices: list[int] = []
    for raw in lines:
        if not raw.startswith("data:"):
            continue
        payload = raw[len("data:") :].strip()
        if payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
        for tc in delta.get("tool_calls") or []:
            indices.append(tc.get("index"))
    assert indices == [0, 1], indices


_TOOL_TEXT = {"type": "text", "text": "sunny"}
_TOOL_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


@pytest.mark.parametrize(
    ("content", "output"),
    [
        ("sunny", "sunny"),
        ([_TOOL_TEXT, _TOOL_TEXT], "sunnysunny"),
        (
            [_TOOL_TEXT, _TOOL_IMAGE],
            [
                {"type": "input_text", "text": "sunny"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        ),
    ],
)
def test_responses_follow_up_tool_result_uses_function_call_output_items(
    monkeypatch, content, output
):
    """A follow-up turn must send tool history as function_call and function_call_output input items."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse(
                [
                    {"type": "response.created"},
                    {"type": "response.completed", "response": {}},
                ]
            ),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        await _collect(
            client._stream_openai_responses(
                messages = [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_xyz",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"SF"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_xyz",
                        "content": content,
                    },
                    {"role": "user", "content": "thanks"},
                ],
                model = "gpt-5.5",
                temperature = 0.7,
                top_p = 0.95,
                max_tokens = None,
                enable_thinking = None,
                reasoning_effort = None,
            )
        )
        await client.close()

    _drive(run())
    items = captured["body"]["input"]
    types = [it.get("type") or it.get("role") for it in items]
    assert "function_call" in types, items
    assert "function_call_output" in types, items
    fc = next(it for it in items if it.get("type") == "function_call")
    assert fc["call_id"] == "call_xyz"
    assert fc["name"] == "get_weather"
    assert fc["arguments"] == '{"city":"SF"}'
    fco = next(it for it in items if it.get("type") == "function_call_output")
    assert fco["call_id"] == "call_xyz"
    assert fco["output"] == output


@pytest.mark.parametrize(
    "end_event",
    [
        {"type": "response.incomplete", "response": {}},
        {"type": "response.incomplete", "response": {"status": None}},
        {"type": "response.completed", "response": {"status": "incomplete"}},
    ],
)
@pytest.mark.parametrize(
    "output_event",
    [
        {"type": "response.output_text.delta", "delta": "partial"},
        {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        },
    ],
    ids = ["text", "tool_call"],
)
@pytest.mark.parametrize(
    "details, expected",
    [({}, "length"), ({"incomplete_details": {"reason": "content_filter"}}, "content_filter")],
)
def test_responses_response_incomplete_maps_to_cut_off_finish_reason(
    monkeypatch, end_event, output_event, details, expected
):
    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            output_event,
            {**end_event, "response": {**end_event["response"], **details}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        lines = await _collect(
            client._stream_openai_responses(
                messages = [{"role": "user", "content": "hi"}],
                model = "gpt-5.5",
                temperature = 0.7,
                top_p = 0.95,
                max_tokens = 4,
                enable_thinking = None,
                reasoning_effort = None,
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    finish_reasons = [
        json.loads(line[len("data:") :].strip())["choices"][0]["finish_reason"]
        for line in lines
        if line.startswith("data:") and line[len("data:") :].strip() not in ("", "[DONE]")
    ]
    assert [reason for reason in finish_reasons if reason] == [expected]


def test_responses_reasoning_effort_included_when_requested(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = "high",
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "high", "summary": "auto"}


def test_responses_reasoning_summary_omitted_for_o3(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "o3",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = "high",
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "high"}


def test_responses_reasoning_summary_omitted_for_o3_with_enable_thinking(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "o3",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = True,
            reasoning_effort = None,
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "medium"}


def test_responses_reasoning_effort_none_omits_summary(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = "none",
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "none"}


def test_responses_reasoning_effort_xhigh_passthrough(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = None,
            reasoning_effort = "xhigh",
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "xhigh", "summary": "auto"}


def test_responses_enable_thinking_false_maps_to_reasoning_none(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = _responses_sse([{"type": "response.completed", "response": {}}]),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = _make_client()
        async for _ in client._stream_openai_responses(
            messages = [{"role": "user", "content": "hi"}],
            model = "gpt-5.5",
            temperature = 0.7,
            top_p = 0.95,
            max_tokens = None,
            enable_thinking = False,
            reasoning_effort = None,
        ):
            pass
        await client.close()

    _drive(run())
    assert captured["body"]["reasoning"] == {"effort": "none"}


def test_responses_reasoning_summary_wrapped_in_think_tags(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": "plan"},
                        {"type": "summary_text", "text": "act"},
                    ],
                },
            },
            {"type": "response.output_text.delta", "delta": "answer"},
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    lines = _drive(run())
    data_lines = [
        line[len("data:") :].strip()
        for line in lines
        if line.startswith("data:") and line[len("data:") :].strip() not in ("", "[DONE]")
    ]
    payloads = [json.loads(raw) for raw in data_lines]
    combined = "".join(
        payload["choices"][0]["delta"].get("content", "")
        for payload in payloads
        if payload["choices"][0]["delta"]
    )
    assert "<think>plan\n\nact</think>answer" in combined


@pytest.mark.parametrize("with_deltas", (True, False))
def test_responses_streamed_reasoning_summary_shown_once(monkeypatch, with_deltas):
    def summary_part(index: int, deltas: list[str]) -> list[dict]:
        base = {"item_id": "rs_1", "output_index": 0, "summary_index": index}
        return [
            {
                "type": "response.reasoning_summary_part.added",
                **base,
                "part": {"type": "summary_text", "text": ""},
            },
            *(
                {"type": "response.reasoning_summary_text.delta", **base, "delta": d}
                for d in (deltas if with_deltas else ())
            ),
            {
                "type": "response.reasoning_summary_text.done",
                **base,
                "text": "".join(deltas),
            },
            {
                "type": "response.reasoning_summary_part.done",
                **base,
                "part": {"type": "summary_text", "text": "".join(deltas)},
            },
        ]

    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1", "summary": []},
            },
            *summary_part(0, ["Thinking ", "about it."]),
            *summary_part(1, ["Then ", "answering."]),
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        {"type": "summary_text", "text": "Thinking about it."},
                        {"type": "summary_text", "text": "Then answering."},
                    ],
                },
            },
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    lines = _drive(run())
    payloads = [
        json.loads(line[len("data:") :].strip())
        for line in lines
        if line.startswith("data:") and line[len("data:") :].strip() not in ("", "[DONE]")
    ]
    combined = "".join(
        payload["choices"][0]["delta"].get("content", "")
        for payload in payloads
        if payload["choices"][0]["delta"]
    )
    assert combined == "<think>Thinking about it.\n\nThen answering.</think>Hello"


@pytest.mark.parametrize(
    "tool_item",
    (
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "web_search",
            "arguments": '{"query":"unsloth"}',
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "unsloth"},
        },
        {"type": "shell_call", "id": "sh_1", "action": {"commands": ["ls"]}},
        {"type": "image_generation_call", "id": "ig_1", "result": ""},
    ),
    ids = lambda item: item["type"],
)
def test_responses_think_block_closes_before_tool_call(monkeypatch, tool_item):
    def handler(request: httpx.Request) -> httpx.Response:
        base = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
        events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1", "summary": []},
            },
            {"type": "response.reasoning_summary_text.delta", **base, "delta": "Planning "},
            {"type": "response.reasoning_summary_text.delta", **base, "delta": "a tool call."},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "Planning a tool call."}],
                },
            },
            {"type": "response.output_item.added", "output_index": 1, "item": tool_item},
            {"type": "response.output_item.done", "output_index": 1, "item": tool_item},
            {"type": "response.completed", "response": {}},
        ]
        return httpx.Response(
            200,
            content = _responses_sse(events),
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    lines = _drive(run())
    payloads = [
        json.loads(line[len("data:") :].strip())
        for line in lines
        if line.startswith("data:") and line[len("data:") :].strip() not in ("", "[DONE]")
    ]
    tool_at = next(
        i
        for i, payload in enumerate(payloads)
        if payload.get("_toolEvent")
        or (payload["choices"] and payload["choices"][0]["delta"].get("tool_calls"))
    )

    def text(chunks: list[dict]) -> str:
        return "".join(
            chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk["choices"]
        )

    assert text(payloads[:tool_at]) == "<think>Planning a tool call.</think>"
    assert text(payloads[tool_at:]) == ""


@pytest.mark.parametrize(
    ("body", "expected"),
    (
        (
            '{"error": {"message": "You have no credits remaining.",'
            ' "type": "insufficient_quota", "code": "credit_balance_exhausted"}}',
            "You have no credits remaining. (credit_balance_exhausted)",
        ),
        (
            '{"type":"error","error":{"type":"invalid_request_error",'
            '"message":"`temperature` is deprecated for this model."},"request_id":"req_1"}',
            "`temperature` is deprecated for this model. (invalid_request_error)",
        ),
        (
            '{"error": {"code": 400, "message": "API key not valid.",'
            ' "status": "INVALID_ARGUMENT"}}',
            "API key not valid. (INVALID_ARGUMENT)",
        ),
        ('{"detail": "Model unavailable"}', "Model unavailable"),
        (
            '{"detail": [{"loc": ["body", "model"], "msg": "field required"},'
            ' {"msg": "bad temperature"}]}',
            "field required; bad temperature",
        ),
        ("Timeout waiting for openai response", "Timeout waiting for openai response"),
        ("", "openai returned HTTP 500 with no error details."),
        ('{"error": {}}', "openai returned HTTP 500 with no error details."),
        ('{"detail": []}', "openai returned HTTP 500 with no error details."),
        ('{"detail": {"weird": 1}}', "openai returned HTTP 500 with no error details."),
    ),
)
def test_upstream_error_body_reduced_to_its_message(body, expected):
    assert ep_mod._readable_provider_error(500, body, "openai") == expected


def test_error_sse_line_carries_no_json_blob(monkeypatch):
    """A raw upstream body must not reach the client as nested JSON."""
    line = ep_mod._error_sse_line(
        429,
        '{"error": {"message": "Rate limit reached.", "code": "rate_limit_exceeded"}}',
        "openai",
    )
    error = json.loads(line[len("data:") :].strip())["error"]
    assert error["message"] == "Rate limit reached. (rate_limit_exceeded)"
    assert "{" not in error["message"]
    assert error["code"] == "429"


def test_error_sse_line_forwards_retry_after():
    """The 200 this rides on has no status line left, so the delay has to travel in the body."""
    body = '{"error": {"message": "Rate limit reached."}}'
    error = json.loads(ep_mod._error_sse_line(429, body, "openai", "30")[len("data:") :])["error"]
    assert error["retry_after"] == "30"
    plain = json.loads(ep_mod._error_sse_line(429, body, "openai")[len("data:") :])["error"]
    assert "retry_after" not in plain
