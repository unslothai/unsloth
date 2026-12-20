# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio-measured timings on provider usage chunks, so API connections show tok/s like llama.cpp."""

import asyncio
import json
import types

import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import with_studio_timings


def _data(payload) -> str:
    return "data: " + json.dumps(payload)


def _delta(**delta) -> str:
    return _data({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})


def _usage(**usage) -> str:
    return _data({"choices": [], "usage": usage})


@pytest.fixture
def clock(monkeypatch):
    """Each time.monotonic() call reads the next tick; asyncio keeps the real clock."""
    ticks: list[float] = []
    monkeypatch.setattr(ep_mod, "time", types.SimpleNamespace(monotonic = lambda: ticks.pop(0)))
    return ticks


def _run(lines: list[str]) -> list[dict]:
    async def upstream():
        for line in lines:
            yield line

    async def collect():
        return [line async for line in with_studio_timings(upstream())]

    out = asyncio.run(collect())
    return [json.loads(line[5:]) for line in out if line != "data: [DONE]"]


def test_usage_chunk_gets_studio_timings(clock):
    # start 10.0, first delta 10.5, last delta 12.5; the usage chunk reads no clock, so its delay is ignored.
    clock.extend([10.0, 10.5, 12.5])
    chunks = _run(
        [
            _delta(role = "assistant"),
            _delta(content = "Hi"),
            _delta(content = " there"),
            _data({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            _usage(
                prompt_tokens = 109,
                completion_tokens = 40,
                total_tokens = 149,
                prompt_tokens_details = {"cached_tokens": 9},
            ),
            "data: [DONE]",
        ]
    )
    assert all("timings" not in c for c in chunks[:-1])
    t = chunks[-1]["timings"]
    assert t["source"] == "studio"
    assert t["predicted_n"] == 40
    assert t["predicted_ms"] == pytest.approx(2000.0)
    # "Hi" was generated before the window opened: 6 of 8 characters, 30 tokens over 2 s.
    assert t["predicted_per_second"] == pytest.approx(15.0)
    assert t["cache_n"] == 9
    assert t["prompt_n"] == 100
    assert t["prompt_ms"] == pytest.approx(500.0)
    # Queueing and network dominate a remote time to first token, so there is no prompt speed.
    assert "prompt_per_second" not in t


def test_upstream_timings_are_never_overridden(clock):
    clock.extend([0.0, 1.0, 2.0])
    real = {"predicted_n": 5, "predicted_ms": 50.0, "predicted_per_second": 100.0}
    line = _data({"choices": [], "usage": {"completion_tokens": 5}, "timings": real})
    chunks = _run([_delta(content = "x"), line])
    assert chunks[-1]["timings"] == real


def test_no_usage_means_no_timings(clock):
    clock.extend([0.0, 1.0, 2.0])
    chunks = _run([_delta(content = "x"), _delta(content = "y"), "data: [DONE]"])
    assert all("timings" not in c for c in chunks)


def test_zero_duration_has_no_rates(clock):
    # Content and usage in one chunk at the same instant as the request start.
    clock.extend([3.0, 3.0, 3.0])
    line = _data(
        {
            "choices": [{"index": 0, "delta": {"content": "x"}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1},
        }
    )
    t = _run([line])[0]["timings"]
    assert t["predicted_ms"] == 0.0 and t["prompt_ms"] == 0.0
    assert "predicted_per_second" not in t and "prompt_per_second" not in t


def test_burst_reply_has_no_generation_rate(clock):
    # The whole reply arrives within 1ms (one network read): 186 tokens over 1ms is not a speed.
    clock.extend([1.0, 2.07, 2.071])
    chunks = _run(
        [
            _delta(content = "Sloths move slowly"),
            _delta(content = " because of their diet."),
            _usage(prompt_tokens = 354, completion_tokens = 186),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_n"] == 186
    assert t["predicted_ms"] == pytest.approx(1.0)
    assert "predicted_per_second" not in t
    assert t["prompt_ms"] == pytest.approx(1070.0)


def test_anthropic_cache_read_and_hidden_reasoning(clock):
    clock.extend([0.0, 1.0, 3.0])
    chunks = _run(
        [
            _delta(content = "ans"),
            _delta(content = "wer"),
            _usage(
                prompt_tokens = 30,
                completion_tokens = 28,
                cache_read_input_tokens = 10,
                completion_tokens_details = {"reasoning_tokens": 8},
            ),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["cache_n"] == 10 and t["prompt_n"] == 20
    assert t["predicted_n"] == 20
    assert t["predicted_per_second"] == pytest.approx(5.0)
    # Time to first token spans the hidden reasoning, so it is not reported as prompt time.
    assert "prompt_ms" not in t and "prompt_per_second" not in t


def test_reasoning_streamed_in_full_before_a_short_answer_is_rated_with_it(clock):
    # 382 reasoning tokens at ~4 chars/token, then a 42-token answer at ~8 chars/token.
    clock.extend([0.0, 1.0, 2.0, 3.0])
    chunks = _run(
        [
            _delta(reasoning = "r" * 758),
            _delta(reasoning = "r" * 758),
            _delta(content = "a" * 342),
            _usage(completion_tokens = 424, completion_tokens_details = {"reasoning_tokens": 382}),
        ]
    )
    assert chunks[-1]["timings"]["predicted_n"] == 424


def test_reasoning_repeated_in_aliases_counts_once(clock):
    # OpenRouter sends one thought as both `reasoning` and `reasoning_details` text.
    clock.extend([0.0, 1.0, 2.0])
    thought = "r" * 160
    chunks = _run(
        [
            _delta(
                reasoning = thought, reasoning_details = [{"type": "reasoning.text", "text": thought}]
            ),
            _delta(content = "a" * 160),
            _usage(completion_tokens = 80, completion_tokens_details = {"reasoning_tokens": 40}),
        ]
    )
    # Half the reply arrived after the first chunk: 40 tokens over 1 s.
    assert chunks[-1]["timings"]["predicted_per_second"] == pytest.approx(40.0)


def test_generated_image_reply_has_no_generation_rate(clock):
    # A Gemini image model streams a caption, then the image as a tool event; usage counts both.
    clock.extend([0.0, 1.0, 1.1, 1.2])
    image = _data(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
            "_toolEvent": {
                "type": "tool_end",
                "tool_call_id": "img_1",
                "image_b64": "iVBORw0KGgo=",
            },
        }
    )
    chunks = _run(
        [
            _delta(content = "A sloth"),
            _delta(content = " on a"),
            _delta(content = " branch."),
            image,
            _usage(prompt_tokens = 20, completion_tokens = 1300),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_n"] == 1300
    assert "predicted_per_second" not in t


def test_multi_token_chunks_rate_only_tokens_inside_the_window(clock):
    # 3 chunks of 100 tokens 1 s apart: decoding took 3 s, the window from first to last delta 2 s.
    clock.extend([0.0, 1.0, 2.0, 3.0])
    chunks = _run(
        [
            _delta(content = "a" * 400),
            _delta(content = "b" * 400),
            _delta(content = "c" * 400),
            _usage(prompt_tokens = 50, completion_tokens = 300),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_n"] == 300
    assert t["predicted_per_second"] == pytest.approx(100.0)


def _answer_only_rate(clock, reasoning_deltas: list[str]) -> dict:
    # Reasoning at 1 s, then answer chunks at 2 s and 3 s; usage reports 1,300 of 1,315 tokens as
    # reasoning, far more than the few characters streamed.
    clock.extend([0.0] + [1.0] * len(reasoning_deltas) + [2.0, 3.0])
    chunks = _run(
        reasoning_deltas
        + [
            _delta(content = "ab"),
            _delta(content = "cd"),
            _usage(
                prompt_tokens = 40,
                completion_tokens = 1315,
                completion_tokens_details = {"reasoning_tokens": 1300},
            ),
        ]
    )
    return chunks[-1]["timings"]


def test_reasoning_streamed_in_full_is_rated_with_the_answer(clock):
    # 80 reasoning tokens over two chunks, then 40 answer tokens: 40 tokens per chunk, 1 s apart.
    clock.extend([0.0, 1.0, 2.0, 3.0])
    chunks = _run(
        [
            _delta(reasoning_content = "r" * 160),
            _delta(reasoning_content = "r" * 160),
            _delta(content = "a" * 160),
            _usage(
                prompt_tokens = 40,
                completion_tokens = 120,
                completion_tokens_details = {"reasoning_tokens": 80},
            ),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_n"] == 120
    assert t["predicted_ms"] == pytest.approx(2000.0)
    assert t["predicted_per_second"] == pytest.approx(40.0)
    assert t["prompt_ms"] == pytest.approx(1000.0)


def test_reported_reasoning_is_rated_over_the_answer_alone(clock):
    t = _answer_only_rate(clock, [_delta(reasoning_content = "think")])
    assert t["predicted_n"] == 15
    assert t["predicted_ms"] == pytest.approx(1000.0)
    # Half the answer text arrived after the first answer chunk: 7.5 tokens over 1 s.
    assert t["predicted_per_second"] == pytest.approx(7.5)
    assert t["prompt_n"] == 40 and "prompt_ms" not in t


def test_reasoning_summary_split_across_think_content_is_not_answer(clock):
    # The Responses path streams its reasoning summary as <think> content over several deltas.
    t = _answer_only_rate(clock, [_delta(content = "<think>sum"), _delta(content = "mary</think>")])
    assert t["predicted_n"] == 15
    assert t["predicted_per_second"] == pytest.approx(7.5)


def test_unreported_streamed_reasoning_counts_as_generated(clock):
    clock.extend([0.0, 1.0, 3.0])
    chunks = _run(
        [
            _delta(reasoning_content = "ab"),
            _delta(content = "cd"),
            _usage(prompt_tokens = 40, completion_tokens = 28),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_n"] == 28
    assert t["predicted_per_second"] == pytest.approx(7.0)
    assert t["prompt_ms"] == pytest.approx(1000.0)


def test_signature_metadata_is_not_generated_text(clock):
    # Gemini 3 sends the answer in one chunk, then a signature-only delta.
    clock.extend([0.0, 1.0, 1.1])
    google = {"thought_signature": "s" * 500, "answer_part": {"text": "x" * 100}}
    chunks = _run(
        [
            _delta(content = "x" * 100, extra_content = {"google": google}),
            _delta(content = "", extra_content = {"google": {"thought_signature": "s" * 500}}),
            _usage(prompt_tokens = 40, completion_tokens = 25),
        ]
    )
    t = chunks[-1]["timings"]
    assert t["predicted_ms"] == 0.0
    assert "predicted_per_second" not in t


_PROVIDER_SSE = (
    "".join(
        f"data: {json.dumps(chunk)}\n\n"
        for chunk in (
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]},
            {"choices": [{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}},
        )
    )
    + "data: [DONE]\n\n"
)


def _mock_provider(monkeypatch):
    import httpx

    def handle(_request):
        return httpx.Response(
            200, headers = {"content-type": "text/event-stream"}, content = _PROVIDER_SSE.encode()
        )

    client = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(ep_mod, "_http_client", client)
    return client


def _usage_timings(lines) -> list:
    found = []
    for part in lines:
        part = part.decode() if isinstance(part, bytes) else part
        for line in part.splitlines():
            if line.startswith("data: {"):
                chunk = json.loads(line[6:])
                if chunk.get("usage") and "timings" in chunk:
                    found.append(chunk["timings"])
    return found


def test_chat_proxy_stream_carries_studio_timings(monkeypatch):
    from types import SimpleNamespace

    import routes.inference as inference_route
    from core.inference.api_monitor import ApiMonitor
    from models.inference import ChatCompletionRequest

    async def run():
        client = _mock_provider(monkeypatch)
        monkeypatch.setattr(inference_route, "api_monitor", ApiMonitor(max_entries = 3))
        payload = ChatCompletionRequest(
            messages = [{"role": "user", "content": "hi"}],
            stream = True,
            provider_type = "mistral",
            external_model = "mistral-medium-latest",
            stream_options = {"include_usage": True},
        )

        async def disconnected():
            return False

        request = SimpleNamespace(
            headers = {},
            state = SimpleNamespace(skip_api_monitor = False),
            url = SimpleNamespace(path = "/v1/chat/completions"),
            method = "POST",
            is_disconnected = disconnected,
        )
        response = await inference_route._proxy_to_external_provider(payload, request)
        body = [part async for part in response.body_iterator]
        await client.aclose()
        return body

    [timings] = _usage_timings(asyncio.run(run()))
    assert timings["source"] == "studio"
    assert timings["predicted_n"] == 2 and timings["prompt_n"] == 12


def test_anthropic_proxy_stream_has_no_studio_timings(monkeypatch):
    from types import SimpleNamespace

    import routes.inference as inference_route
    from core.inference.api_monitor import ApiMonitor
    from core.inference.external_provider import ExternalProviderClient
    from models.inference import ChatCompletionRequest

    async def translated(self, **_kwargs):
        for line in _PROVIDER_SSE.split("\n\n"):
            if line:
                yield line

    monkeypatch.setattr(ExternalProviderClient, "stream_chat_completion", translated)

    async def run():
        monkeypatch.setattr(inference_route, "api_monitor", ApiMonitor(max_entries = 3))
        payload = ChatCompletionRequest(
            messages = [{"role": "user", "content": "hi"}],
            stream = True,
            provider_type = "anthropic",
            external_model = "claude-sonnet-5-5",
            stream_options = {"include_usage": True},
        )

        async def disconnected():
            return False

        request = SimpleNamespace(
            headers = {},
            state = SimpleNamespace(skip_api_monitor = False),
            url = SimpleNamespace(path = "/v1/chat/completions"),
            method = "POST",
            is_disconnected = disconnected,
        )
        response = await inference_route._proxy_to_external_provider(payload, request)
        return [part async for part in response.body_iterator]

    body = asyncio.run(run())
    assert any('"usage"' in (p.decode() if isinstance(p, bytes) else p) for p in body)
    assert _usage_timings(body) == []


def test_anthropic_and_copilot_fold_unseen_reasoning():
    from core.inference.external_provider import ExternalProviderClient

    def folds(provider_type, base_url):
        client = ExternalProviderClient(provider_type = provider_type, base_url = base_url, api_key = "k")
        return client.folds_unseen_reasoning

    assert folds("anthropic", "https://api.anthropic.com/v1")
    assert folds("github_copilot", "https://github.com")
    assert not folds("openai", "https://api.openai.com/v1")
    assert not folds("gemini", "https://generativelanguage.googleapis.com/v1beta")


def test_tool_transport_stream_carries_studio_timings(monkeypatch):
    import threading

    from core.inference.external_provider import ExternalProviderClient
    from core.inference.external_tool_transport import OAICompatTransport

    async def run():
        http = _mock_provider(monkeypatch)
        client = ExternalProviderClient(
            provider_type = "vllm", base_url = "http://self-hosted.example/v1", api_key = ""
        )
        transport = OAICompatTransport(client, model = "local-model")
        lines = [
            line
            async for line in transport.stream(
                messages = [{"role": "user", "content": "hi"}],
                tools = None,
                tool_choice = "auto",
                cancel_event = threading.Event(),
            )
        ]
        await http.aclose()
        return lines

    [timings] = _usage_timings(asyncio.run(run()))
    assert timings["source"] == "studio" and timings["predicted_n"] == 2


@pytest.mark.parametrize(
    "reasoning_delta",
    [
        {"content": "<think>plan</think>"},
        {"reasoning_details": [{"type": "reasoning.text", "text": "plan"}]},
        {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "plan"}]}]},
    ],
)
def test_reasoning_streamed_in_other_shapes_is_not_answer(clock, reasoning_delta):
    t = _answer_only_rate(clock, [_delta(**reasoning_delta)])
    assert t["predicted_n"] == 15
    assert t["predicted_per_second"] == pytest.approx(7.5)


def test_monitor_skips_studio_decode_span(monkeypatch):
    import routes.inference as inference_route
    from core.inference.api_monitor import ApiMonitor

    monitor = ApiMonitor(max_entries = 3)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    entry_id = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi")
    timings = {"source": "studio", "predicted_n": 186, "predicted_ms": 1.0}
    inference_route._monitor_usage(entry_id, {"completion_tokens": 186}, timings = timings)
    row = monitor.snapshot()[0]
    assert row.get("decode_ms") is None


def test_managed_loopback_transport_adds_no_studio_timings(monkeypatch):
    import threading

    from core.inference.external_provider import ExternalProviderClient
    from core.inference.external_tool_transport import OAICompatTransport

    async def run():
        http = _mock_provider(monkeypatch)
        client = ExternalProviderClient(
            provider_type = "vllm", base_url = "http://self-hosted.example/v1", api_key = ""
        )
        client._managed_loopback = True
        monkeypatch.setattr(ep_mod, "_loopback_http_client", http, raising = False)
        transport = OAICompatTransport(client, model = "local-model")
        lines = [
            line
            async for line in transport.stream(
                messages = [{"role": "user", "content": "hi"}],
                tools = None,
                tool_choice = "auto",
                cancel_event = threading.Event(),
            )
        ]
        await http.aclose()
        return lines

    assert _usage_timings(asyncio.run(run())) == []


def test_encrypted_reasoning_details_stay_hidden(clock):
    clock.extend([0.0, 1.0, 3.0])
    blob = {"type": "reasoning.encrypted", "data": "gAAAA==", "format": "openai-responses-v1"}
    chunks = _run(
        [
            _delta(content = "ans", reasoning_details = [blob]),
            _delta(content = "wer"),
            _usage(completion_tokens = 28, completion_tokens_details = {"reasoning_tokens": 8}),
        ]
    )
    assert chunks[-1]["timings"]["predicted_n"] == 20
