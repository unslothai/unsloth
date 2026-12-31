# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from core.inference import external_provider as ep
from core.inference.reported_cost import reported_cost, with_reported_cost

TOKENS = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def _gateway(**fields) -> dict:
    delta = {"provider_metadata": {"gateway": fields}}
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]}


def _usage(**extra) -> dict:
    return {"choices": [], "usage": {**TOKENS, **extra}}


def _sent(kind: str, *chunks) -> list[str]:
    async def lines():
        for chunk in chunks:
            yield chunk if isinstance(chunk, str) else "data: " + json.dumps(chunk)

    async def collect():
        return [line async for line in with_reported_cost(kind, lines())]

    return asyncio.run(collect())


@pytest.mark.parametrize(
    ("kind", "chunks", "nano"),
    [
        ("openrouter", [_usage(cost = 0.00492)], 4_920_000),
        ("openrouter", [_usage(cost = 0)], 0),
        (
            "openrouter",
            [_usage(cost = 0.001, is_byok = True, cost_details = {"upstream_inference_cost": 0.02})],
            21_000_000,
        ),
        ("openrouter", [_usage(cost = 0.001, is_byok = True)], None),
        ("openrouter", [_usage(cost = -1)], None),
        ("openrouter", [_usage(cost = True)], None),
        ("openrouter", [_usage(cost = "nan")], None),
        ("openrouter", [_usage()], None),
        ("vercel", [_gateway(cost = "0.0045", gatewayCost = "0.0046"), _usage()], 4_600_000),
        ("vercel", [_gateway(cost = "0.0045"), _usage()], 4_500_000),
        ("vercel", [_usage(cost = 0.0045)], 4_500_000),
        ("xai", [_usage(cost_in_usd_ticks = 37_756_000)], 3_775_600),
        ("xai", [_usage(cost_in_usd_ticks = 1.5)], None),
    ],
)
def test_a_providers_charge_is_read_in_billionths_of_a_dollar(kind, chunks, nano):
    last = json.loads(_sent(kind, *chunks)[-1].removeprefix("data: "))
    assert reported_cost(last["usage"]) == nano
    assert {key: last["usage"][key] for key in TOKENS} == TOKENS


def test_a_reply_that_is_not_streamed_keeps_its_charge():
    (line,) = _sent("openrouter", json.dumps(_usage(cost = 0.00492)))
    assert reported_cost(json.loads(line)["usage"]) == 4_920_000


def test_lines_without_a_charge_pass_through_untouched():
    lines = [": heartbeat", 'data: {"usage": broken', "data: [DONE]", 'data:  {"usage":{"a":1}}']
    assert _sent("openrouter", *lines) == lines


@pytest.mark.parametrize(
    ("kind", "nano"), [("openrouter", 4_920_000), ("kimi", None), ("custom", None)]
)
def test_only_providers_that_bill_in_dollars_are_believed(kind, nano, monkeypatch):
    async def handler(request: httpx.Request) -> httpx.Response:
        chunks = [{"choices": [{"index": 0, "delta": {"content": "hi"}}]}, _usage(cost = 0.00492)]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200, text = body + "data: [DONE]\n\n", headers = {"Content-Type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(ep, "_client", lambda: client)
    provider = ep.ExternalProviderClient(kind, "https://p.test/v1", "key")

    async def usage():
        found = None
        messages = [{"role": "user", "content": "hi"}]
        async for line in provider.stream_chat_completion(messages, "m"):
            if '"usage"' in line:
                found = json.loads(line.removeprefix("data:"))["usage"]
        return found

    assert reported_cost(asyncio.run(usage())) == nano
