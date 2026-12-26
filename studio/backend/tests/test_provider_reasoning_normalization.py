# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient
from core.inference.sse_control_frames import delta_reasoning_text


THOUGHT = ["I need ", "to think ", "about this."]
ANSWER = ["The ", "answer."]


def _chunk(delta: dict) -> str:
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"


def _ollama() -> str:
    return "".join(_chunk({"content": "", "reasoning": t}) for t in THOUGHT)


def _deepseek() -> str:
    return "".join(_chunk({"reasoning_content": t}) for t in THOUGHT)


def _openrouter() -> str:
    return "".join(
        _chunk({"reasoning": t, "reasoning_details": [{"type": "reasoning.text", "text": t}]})
        for t in THOUGHT
    )


def _openrouter_encrypted() -> str:
    return "".join(
        _chunk(
            {"reasoning": t, "reasoning_details": [{"type": "reasoning.encrypted", "data": "zz"}]}
        )
        for t in THOUGHT
    )


SHAPES = {
    "ollama": _ollama,
    "deepseek": _deepseek,
    "openrouter": _openrouter,
    "openrouter_encrypted": _openrouter_encrypted,
}


def _relay(body: str) -> list[str]:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content = body, headers = {"content-type": "text/event-stream"})

    ep_mod._http_client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    client = ExternalProviderClient(
        provider_type = "ollama", base_url = "http://endpoint.invalid/v1", api_key = ""
    )

    async def run() -> list[str]:
        return [
            line
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "ping"}], model = "m"
            )
        ]

    return asyncio.new_event_loop().run_until_complete(run())


def _consume(lines: list[str]) -> dict:
    seen = {"research_reasoning": "", "research_report": "", "rendered": "", "output": False}
    for line in lines:
        if not line.startswith("data: ") or line[6:].strip() in ("", "[DONE]"):
            continue
        for choice in json.loads(line[6:]).get("choices", []):
            delta = choice.get("delta") or {}
            thought = delta.get("reasoning_content")
            text = delta.get("content")
            read = delta_reasoning_text(delta)
            if read:
                seen["research_reasoning"] += read
                seen["output"] = True
            if isinstance(text, str) and text:
                seen["research_report"] += text
                seen["output"] = True
            details = delta.get("reasoning_details")
            seen["rendered"] += thought if isinstance(thought, str) else ""
            if isinstance(details, list):
                seen["rendered"] += "".join(
                    p.get("text") if isinstance(p, dict) and isinstance(p.get("text"), str) else ""
                    for p in details
                )
    return seen


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_thinking_is_rendered_exactly_once(shape):
    seen = _consume(_relay(SHAPES[shape]() + "".join(_chunk({"content": c}) for c in ANSWER)))

    assert seen["rendered"] == "".join(THOUGHT)
    assert seen["research_report"] == "".join(ANSWER)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_reasoning_only_prefix_is_already_output(shape):
    """#8838: the first-output budget must be disarmed before any content arrives."""
    seen = _consume(_relay(SHAPES[shape]()))

    assert seen["research_reasoning"] == "".join(THOUGHT)
    assert seen["output"] is True
    assert seen["research_report"] == ""


def test_openrouter_text_details_stay_the_only_copy():
    """Renaming the alias when reasoning_details has the text doubles the thinking."""
    seen = _consume(_relay(_openrouter()))

    assert seen["rendered"] == "".join(THOUGHT)
    assert seen["research_reasoning"] == "".join(THOUGHT)


def test_canonical_reasoning_wins_over_a_details_copy():
    details = [{"type": "reasoning.text", "text": "copy"}, None, {"text": 3}]
    assert delta_reasoning_text({"reasoning_content": "a", "reasoning_details": details}) == "a"
    assert delta_reasoning_text({"reasoning_content": " ", "reasoning_details": details}) == "copy"
    assert delta_reasoning_text({"reasoning_content": " "}) == " "
    assert delta_reasoning_text({"reasoning_content": None, "reasoning_details": "x"}) == ""


async def _alines(lines):
    for line in lines:
        yield line.strip() + "\n\n"


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_every_connection_reader_keeps_the_thinking(shape):
    from core.scheduled_tasks.scheduler import _ToolSteps
    from routes import inference

    lines = _relay(SHAPES[shape]() + _chunk({"content": "The answer."}))
    thought = "".join(THOUGHT)

    steps = _ToolSteps()
    collected = asyncio.run(inference._collect_chat_completion(steps.relay(_alines(lines)), "m"))
    message = json.loads(collected.body)["choices"][0]["message"]
    assert message["reasoning_content"] == steps.reasoning == thought

    async def anthropic() -> str:
        events = inference._anthropic_events_from_openai_sse(_alines(lines), "msg", "m")
        return "".join([event async for event in events])

    deltas = [
        json.loads(line[6:]).get("delta", {})
        for line in asyncio.run(anthropic()).splitlines()
        if line.startswith("data: ")
    ]
    assert "".join(d.get("thinking", "") for d in deltas) == thought

    translator = inference._ResponsesStreamTranslator(
        payload = inference.ResponsesRequest(model = "m", input = "hi"),
        chat_req = inference.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}]),
        request = None,
        monitor_id = None,
        resp_id = "resp_1",
        created_at = 1,
        model = "m",
        context_length = None,
        parse_think_markers = True,
        healer = None,
        connection = True,
    )
    events = [
        json.loads(line[6:])
        for data in lines
        if data.startswith("data: {")
        for event in translator.feed(json.loads(data[6:]))
        for line in event.splitlines()
        if line.startswith("data: ")
    ]
    streamed = [e["delta"] for e in events if e["type"].startswith("response.reasoning")]
    assert "".join(streamed) == thought
