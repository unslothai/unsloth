# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp connection sends the effort levels the template llama-server serves takes (#22192)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import external_provider as ep_mod  # noqa: E402
from core.inference.external_provider import (  # noqa: E402
    ExternalProviderClient,
    efforts_beyond_template,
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
    "{%- for message in messages %}{{ message.content }}"
    "{%- if preserve_thinking | default(true) %}{{ message.reasoning_content }}{% endif %}{% endfor -%}"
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


EFFORT_ONLY_TEMPLATE = "{{- 'Reasoning: ' + (reasoning_effort | default('medium')) }}"
MISTRAL4_TEMPLATE = (
    "{%- if reasoning_effort is not defined or reasoning_effort is none -%}"
    "{%- set reasoning_effort = 'none' -%}{%- endif -%}"
    "{%- if reasoning_effort not in ['none', 'high'] -%}{{- raise_exception('no') -}}{%- endif -%}"
    "{{ reasoning_effort }}"
)
NO_THINK_TEMPLATE = MISTRAL4_TEMPLATE.replace("'none'", "'no_think'")
ALWAYS_THINKS_TEMPLATE = "{{ '<think>' }}{{ messages[0].content.split('</think>')[-1] }}"


def _capabilities(rows, templates) -> tuple[list, list]:
    asked = []

    class Handler(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            if url.path == "/props":
                model = parse_qs(url.query)["model"][0]
                asked.append(model)
                payload = {"chat_template": templates[model]} if templates.get(model) else {}
            else:
                payload = {"data": rows}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ep_mod._served_templates.clear()
    found = []
    with _Server(handler = Handler) as server:

        async def go() -> None:
            client = ExternalProviderClient("llama_cpp", server.base_url, "")
            found.extend(await client.served_model_capabilities())

        _run(go)
    return found, asked


@pytest.mark.parametrize(
    "template,efforts,mandatory",
    [
        (QWEN4_TEMPLATE, ["low", "high", "xhigh"], False),
        (PLAIN_TEMPLATE, None, False),
        (EFFORT_ONLY_TEMPLATE, ["low", "medium", "high"], True),
        (MISTRAL4_TEMPLATE, ["high"], False),
        (NO_THINK_TEMPLATE, ["high"], False),
        (ALWAYS_THINKS_TEMPLATE, None, True),
    ],
)
def test_a_renamed_model_reports_the_thinking_controls_of_its_template(
    template, efforts, mandatory
):
    [entry], _ = _capabilities([{"id": "my-finetune-iq4_xs"}], {"my-finetune-iq4_xs": template})
    assert entry["id"] == "my-finetune-iq4_xs"
    assert entry["reasoning"]["supported_efforts"] == efforts
    assert entry["reasoning"]["mandatory"] is mandatory
    assert entry["reasoning"]["preserve_thinking_default"] is (template is QWEN4_TEMPLATE)


def test_a_connection_reports_every_template_that_can_keep_thoughts():
    switch = QWEN4_TEMPLATE.replace("preserve_thinking | default(true)", "preserve_thinking")
    for template, kept in ((QWEN4_TEMPLATE, True), (switch, True), (PLAIN_TEMPLATE, False)):
        [entry], _ = _capabilities([{"id": "m"}], {"m": template})
        assert entry["reasoning"]["preserve_thinking_default"] is kept


@pytest.mark.parametrize(
    "template,sent",
    [(MISTRAL4_TEMPLATE, "none"), (NO_THINK_TEMPLATE, "no_think"), (EFFORT_ONLY_TEMPLATE, None)],
)
def test_off_reaches_a_template_whose_only_switch_is_a_level(template, sent):
    for thinking in (True, None):
        assert _sent(template, "none", enable_thinking = thinking).get("reasoning_effort") == sent
        controls = dict(
            llama_cpp_template_controls(thinking, "none", None, served_template = template)
        )
        assert controls.get("reasoning_effort") == sent
    assert _sent(template, "high")["reasoning_effort"] == "high"


GLM_TEMPLATE = (
    "{%- set effort = 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' -%}"
    "{%- if enable_thinking is not defined or enable_thinking -%}Reasoning Effort: {{ effort }}{%- endif -%}"
)


@pytest.mark.parametrize(
    "template,default",
    [
        (
            QWEN4_TEMPLATE
            + "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{{ effort }}",
            "high",
        ),
        (GLM_TEMPLATE, "max"),
        # Strata's Qwen template reads high as xhigh, its default, so both render alike.
        (
            "{%- set effort = reasoning_effort|default('xhigh') -%}"
            "{%- if effort == 'high' -%}{%- set effort = 'xhigh' -%}{%- endif -%}"
            "{%- if enable_thinking and effort in ('xhigh', 'medium', 'low') -%}{{ effort }}{%- endif -%}",
            "xhigh",
        ),
        (EFFORT_ONLY_TEMPLATE, "medium"),
        (MISTRAL4_TEMPLATE, "none"),
        (NO_THINK_TEMPLATE, "none"),
        (QWEN4_TEMPLATE, None),
    ],
)
def test_a_renamed_model_reports_the_level_its_template_uses_when_none_is_sent(template, default):
    [entry], _ = _capabilities([{"id": "my-finetune"}], {"my-finetune": template})
    assert entry["reasoning"]["default_effort"] == default


def test_a_template_without_thinking_reports_none_and_a_missing_one_reports_nothing():
    assert _capabilities([{"id": "m"}], {"m": "{{ messages[0].content }}"})[0] == [
        {"id": "m", "reasoning": None}
    ]
    assert _capabilities([{"id": "m"}], {})[0] == []


def test_only_models_already_loaded_are_asked_for_their_template():
    rows = [
        {"id": "up", "status": {"value": "loaded"}},
        {"id": "down", "status": {"value": "unloaded"}},
        {"id": "starting", "status": {"value": "loading"}},
    ]
    found, asked = _capabilities(rows, dict.fromkeys(("up", "down", "starting"), QWEN4_TEMPLATE))
    assert asked == ["up"]
    assert [entry["id"] for entry in found] == ["up"]
    assert _capabilities([rows[1]], {"down": QWEN4_TEMPLATE}) == ([], [])
    assert _capabilities([{"id": "a"}, {"id": "b"}], {"a": QWEN4_TEMPLATE}) == ([], [])


def test_discovery_does_not_reload_an_evicted_model_or_cache_a_miss_for_chat():
    queries = []

    class Handler(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            if url.path == "/props":
                query = parse_qs(url.query)
                queries.append(query)
                # The router evicted this model between /models and /props.
                if query.get("autoload") == ["false"]:
                    self.send_error(404)
                    return
                payload = {"chat_template": QWEN4_TEMPLATE}
            else:
                payload = {"data": [{"id": "a", "status": {"value": "loaded"}}]}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ep_mod._served_templates.clear()
    with _Server(handler = Handler) as server:

        async def go() -> None:
            client = ExternalProviderClient("llama_cpp", server.base_url, "")
            assert await client.served_model_capabilities() == []
            assert await client.served_chat_template("a") == QWEN4_TEMPLATE

        _run(go)
    assert queries == [{"model": ["a"], "autoload": ["false"]}, {"model": ["a"]}]


# Basalt has no Jinja template for Qwen 4: /props names its encoder and /models lists the levels.
BASALT_TEMPLATE = "qwen4 encoder (serve/models/qwen4_encoding.py)"
BASALT_ROW = {
    "id": "qwen4-35b-a3b.basalt",
    "status": {"value": "loaded"},
    "reasoning": {"supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"},
}


def _basalt(
    kind,
    picked,
    template = BASALT_TEMPLATE,
    row = BASALT_ROW,
) -> tuple:
    asked = []

    class Handler(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            asked.append(path)
            answers = {"/props": {"chat_template": template}, "/v1/models": {"data": [row]}}
            body = json.dumps(answers.get(path, {})).encode()
            self.send_response(200 if path in answers else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    for cache in (ep_mod._served_templates, ep_mod._published_efforts, ep_mod._served_versions):
        cache.clear()
    with _Server(handler = Handler) as server:
        client = ExternalProviderClient(kind, server.base_url.removesuffix("/v1") + "/v1", "")

        async def go() -> None:
            async for _ in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = BASALT_ROW["id"],
                enable_thinking = True,
                reasoning_effort = picked,
            ):
                pass

        _run(go)
        return server.bodies[-1].get("reasoning_effort"), asked


@pytest.mark.parametrize("kind", ["llama_cpp", "vllm"])
@pytest.mark.parametrize("top", ["xhigh", "max"])
@pytest.mark.parametrize("picked", ["xhigh", "max"])
def test_the_top_level_a_server_lists_reaches_it(kind, top, picked):
    row = {**BASALT_ROW, "reasoning": {"supported_efforts": [top, "high", "low", "none"]}}
    assert _basalt(kind, picked, row = row)[0] == top


@pytest.mark.parametrize("kind", ["llama_cpp", "vllm"])
@pytest.mark.parametrize("picked", ["low", "medium", "high"])
def test_a_common_level_is_sent_as_is_without_reading_the_list(kind, picked):
    sent, asked = _basalt(kind, picked)
    assert sent == picked
    assert "/v1/models" not in asked


def test_levels_of_a_real_template_win_over_the_list():
    sent, asked = _basalt("llama_cpp", "max", template = QWEN4_TEMPLATE)
    assert sent == "xhigh"
    assert "/v1/models" not in asked


@pytest.mark.parametrize("kind,sent", [("llama_cpp", "high"), ("vllm", None)])
def test_a_server_that_lists_no_level_is_sent_what_it_was_before(kind, sent):
    for reasoning in (None, {}, {"supported_efforts": ["none"]}):
        assert _basalt(kind, "xhigh", row = {**BASALT_ROW, "reasoning": reasoning})[0] == sent


@pytest.mark.parametrize("template", [BASALT_TEMPLATE, PLAIN_TEMPLATE, None])
def test_the_listed_levels_are_reported_when_the_template_names_none(template):
    [entry], _ = _capabilities([BASALT_ROW], {BASALT_ROW["id"]: template})
    assert entry["reasoning"]["supported_efforts"] == ["low", "high", "max"]
    assert entry["reasoning"]["default_effort"] == "high"
    assert entry["reasoning"]["mandatory"] is False


def test_a_real_template_is_reported_over_the_listed_levels():
    [entry], _ = _capabilities([BASALT_ROW], {BASALT_ROW["id"]: QWEN4_TEMPLATE})
    assert entry["reasoning"]["supported_efforts"] == ["low", "high", "xhigh"]


@pytest.mark.parametrize("template", [EFFORT_ONLY_TEMPLATE, ALWAYS_THINKS_TEMPLATE])
def test_listed_levels_do_not_give_an_always_on_template_an_off_switch(template):
    row = {**BASALT_ROW, "reasoning": {"supported_efforts": ["max", "high", "low", "none"]}}
    [entry], _ = _capabilities([row], {row["id"]: template})
    assert entry["reasoning"]["supported_efforts"] == ["low", "high", "max"]
    assert entry["reasoning"]["mandatory"] is True


@pytest.mark.parametrize(
    "listed,template,default",
    [
        ("high", EFFORT_ONLY_TEMPLATE, "high"),
        ("none", BASALT_TEMPLATE, "none"),
        ("none", EFFORT_ONLY_TEMPLATE, "medium"),
        (None, EFFORT_ONLY_TEMPLATE, "medium"),
        (None, EFFORT_ONLY_TEMPLATE.replace("medium", "minimal"), None),
    ],
)
def test_the_reported_default_is_one_the_model_offers(listed, template, default):
    reasoning = {"supported_efforts": ["max", "high", "medium"], "default_effort": listed}
    row = {**BASALT_ROW, "reasoning": reasoning}
    [entry], _ = _capabilities([row], {row["id"]: template})
    assert entry["reasoning"]["default_effort"] == default


@pytest.mark.parametrize("statuses,sent", [((503, 200), "high"), ((200, 503), "max")])
def test_the_dated_prompt_and_the_request_use_one_reading_of_the_list(statuses, sent):
    """The proxy route renders the date turn first, then sends the request with the same client."""
    template, answers = EFFORT_ONLY_TEMPLATE, list(statuses)

    class Handler(_Handler):
        def do_GET(self) -> None:  # noqa: N802
            listing = urlsplit(self.path).path == "/v1/models"
            status = answers.pop(0) if listing else 200
            payload = {"data": [BASALT_ROW]} if listing else {"chat_template": template}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ep_mod._served_templates.clear()
    ep_mod._published_efforts.clear()
    model, shown = BASALT_ROW["id"], {}
    with _Server(handler = Handler) as server:
        base_url = server.base_url.removesuffix("/v1") + "/v1"

        async def go() -> None:
            client = ExternalProviderClient("llama_cpp", base_url, "")
            published = await efforts_beyond_template(client, "xhigh", template, model)
            shown.update(
                llama_cpp_template_controls(
                    True, "xhigh", None, served_template = template, model = model, published = published
                )
            )
            # The shared one-minute copy can also run out between the two.
            ep_mod._published_efforts.clear()
            async for _ in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = model,
                enable_thinking = True,
                reasoning_effort = "xhigh",
            ):
                pass

        _run(go)
        assert server.bodies[-1]["reasoning_effort"] == shown["reasoning_effort"] == sent
    assert len(answers) == 1
