# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp connection sends the effort levels the template llama-server serves takes (#22192)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import external_provider as ep_mod  # noqa: E402
from core.inference.external_provider import (  # noqa: E402
    ExternalProviderClient,
    llama_cpp_template_controls,
    llama_server_effort,
)
from test_external_provider_sampling_over_the_wire import _Handler, _run, _Server  # noqa: E402

# Qwen 4's guard, as its GGUF ships it: xhigh | high | low | off, anything else raises.
QWEN4_TEMPLATE = (
    "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
    "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
    "{{- raise_exception('Unexpected reasoning effort') -}}{%- endif -%}"
    "{%- set enable_thinking = enable_thinking | default(none) -%}"
    "{%- for message in messages %}{{ message.content }}{% endfor -%}"
)
# Qwen3.8's: low | medium | xhigh, and high raises.
QWEN38_TEMPLATE = (
    "{%- if enable_thinking is defined and reasoning_effort is defined -%}"
    "{%- if reasoning_effort not in ['low', 'medium', 'xhigh'] -%}"
    "{{ raise_exception('Unexpected reasoning effort') }}{%- endif -%}{%- endif -%}"
)
PLAIN_TEMPLATE = "{%- if enable_thinking -%}<think>{%- endif -%}"


def _props_handler(template):
    class Handler(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"chat_template": template} if template else {}).encode()
            self.send_response(200 if self.path.startswith("/props") else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _sent(
    template,
    reasoning_effort,
    enable_thinking = True,
) -> dict:
    ep_mod._served_templates.clear()
    with _Server(handler = _props_handler(template)) as server:
        client = ExternalProviderClient("llama_cpp", server.base_url, "")

        async def go() -> None:
            async for _ in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "Qwen4-35B-A3B",
                enable_thinking = enable_thinking,
                reasoning_effort = reasoning_effort,
            ):
                pass

        _run(go)
        return server.bodies[-1]


@pytest.mark.parametrize(
    "picked,sent",
    [("xhigh", "xhigh"), ("max", "xhigh"), ("high", "high"), ("medium", "low"), ("low", "low")],
)
def test_qwen4_gets_xhigh_and_never_a_level_its_template_refuses(picked, sent):
    body = _sent(QWEN4_TEMPLATE, picked)
    assert body["reasoning_effort"] == sent
    assert body["chat_template_kwargs"]["enable_thinking"] is True


@pytest.mark.parametrize("picked,sent", [("xhigh", "xhigh"), ("high", "medium"), ("max", "xhigh")])
def test_qwen38_high_no_longer_reaches_a_template_that_raises_on_it(picked, sent):
    assert _sent(QWEN38_TEMPLATE, picked)["reasoning_effort"] == sent


@pytest.mark.parametrize("template", [PLAIN_TEMPLATE, None])
def test_a_template_naming_no_levels_keeps_the_low_medium_high_subset(template):
    assert _sent(template, "xhigh")["reasoning_effort"] == "high"
    assert _sent(template, "minimal")["reasoning_effort"] == "low"
    assert _sent(template, "medium")["reasoning_effort"] == "medium"


def test_thinking_off_still_sends_no_level():
    body = _sent(QWEN4_TEMPLATE, "none", enable_thinking = None)
    assert "reasoning_effort" not in body
    assert body["chat_template_kwargs"]["enable_thinking"] is False


def test_the_probe_controls_match_what_is_sent():
    for effort in ("xhigh", "medium", "max", "none", None):
        body = _sent(QWEN4_TEMPLATE, effort)
        sent = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body:
            sent["reasoning_effort"] = body["reasoning_effort"]
        sent.pop("preserve_thinking", None)
        assert llama_cpp_template_controls(
            True, effort, None, served_template = QWEN4_TEMPLATE, model = "Qwen4-35B-A3B"
        ) == tuple(sorted(sent.items())), effort


def test_llama_server_effort_leaves_non_levels_alone():
    assert llama_server_effort("none", QWEN4_TEMPLATE) == "none"
    assert llama_server_effort("", QWEN4_TEMPLATE) == ""


@pytest.mark.parametrize(
    "model", [r"C:\models\DeepSeek-V4-Flash-Q4_K_M.gguf", "dsv4", "unsloth/DeepSeek-V4-Flash-GGUF"]
)
@pytest.mark.parametrize(
    "picked,sent",
    [("low", "high"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")],
)
def test_deepseek_v4_high_stays_below_max_whatever_the_server_id(model, picked, sent):
    from test_deepseek_v4_thinking_effort import DEEPSEEK_V4_TEMPLATE
    assert llama_server_effort(picked, DEEPSEEK_V4_TEMPLATE, model) == sent
