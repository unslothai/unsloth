# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The live replies guide: which prompts it joins, and that no model loses its own prompt to it."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import routes.inference as inference
import utils.current_date_prompt_settings as date_settings
from core.inference.external_provider import _ollama_own_prompt
from models.inference import ChatCompletionRequest, ChatCountTokensRequest
from utils.live_replies_prompt import fit_live_replies, live_replies_prompt

from .test_current_date_prompt_settings import (
    _CHATML,
    _DAY,
    _DROPS_SYSTEM,
    _HELLO,
    _LINE,
    _QWEN25_LIKE,
    _REFUSES_SYSTEM,
)


def _guide(pages = None) -> str:
    return live_replies_prompt(SimpleNamespace(live_replies = True, live_pages = pages))


_GUIDE = _guide()
_OWN = "You are Qwen, a helpful assistant."
_UNCOPYABLE = _QWEN25_LIKE.replace("{% set sys = 'You", "{% set sys = bos_token + 'You")
_DATED = f"{_LINE}\n\n{_GUIDE}"


@pytest.fixture(autouse = True)
def dates(monkeypatch):
    """A fixed day, and the switch for the date."""
    setting = SimpleNamespace(on = True)
    monkeypatch.setattr(date_settings, "get_current_date_prompt_enabled", lambda: setting.on)
    monkeypatch.setattr(date_settings, "_request_local_date", lambda _request: _DAY)
    monkeypatch.setattr(date_settings, "_server_date", lambda: _DAY)
    monkeypatch.setattr(inference, "_request_local_date", lambda _request: _DAY)
    monkeypatch.setattr(inference, "_request_has_api_key", lambda _request: False)
    return setting


@pytest.mark.parametrize("request_type", [ChatCompletionRequest, ChatCountTokensRequest])
def test_only_a_request_with_the_field_gets_the_guide(request_type):
    for value, expected in ((None, ""), (False, ""), (True, _GUIDE)):
        assert live_replies_prompt(request_type(messages = [_HELLO], live_replies = value)) == expected
    assert live_replies_prompt(request_type(messages = [_HELLO])) == ""
    alone = request_type(messages = [_HELLO], live_pages = "offline")
    assert live_replies_prompt(alone, python = True) == ""
    with pytest.raises(ValidationError):
        request_type(messages = [_HELLO], live_replies = True, live_pages = "yes")


@pytest.mark.parametrize("enabled", [False, True])
def test_client_tools_keep_the_same_undated_prompt_in_count_and_generation(monkeypatch, enabled):
    from .llama_backend_double import FakeLlamaCppBackend
    from .test_ollama_modelfile_system_prompt import _client

    backend = FakeLlamaCppBackend()
    backend.supports_tools = True
    backend.context_length = 65536
    backend._request_reasoning_kwargs = lambda *_: None
    client = _client(backend, monkeypatch)
    data = dict(
        messages = [{"role": "system", "content": "Be brief."}, _HELLO],
        tools = [
            {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
        ],
        live_replies = enabled,
        live_pages = "offline",
    )
    counted = []

    def count(_backend, _payload, messages, *_):
        counted.extend(messages)
        return 1, None, None

    monkeypatch.setattr(inference, "_count_chat_context_tokens", count)
    response = client.post("/chat/count_tokens", json = data)
    assert response.status_code == 200, response.text
    sent = inference._build_openai_passthrough_body(
        ChatCompletionRequest(**data), backend_ctx = 65536, llama_backend = backend
    )
    expected = (_guide("offline") + "\n\n" if enabled else "") + "Be brief."
    assert counted[0]["content"] == sent["messages"][0]["content"] == expected


@pytest.mark.parametrize("endpoint", ["count_tokens", "completions"])
def test_live_pages_use_the_resident_ollama_system_prompt(tmp_path, monkeypatch, endpoint):
    from .llama_backend_double import FakeLlamaCppBackend
    from .test_ollama_modelfile_system_prompt import _SYSTEM, _client, _ollama_ref_with_system

    backend = FakeLlamaCppBackend()
    backend.model_identifier = _ollama_ref_with_system(tmp_path, monkeypatch)
    backend.supports_tools = True
    backend.context_length = 65536
    backend.extra_args = ["--chat-template", "chatml"]
    backend._request_reasoning_kwargs = lambda *_: None
    client = _client(backend, monkeypatch)
    messages = []

    def generate(with_tools = False, **kwargs):
        messages.extend(kwargs["messages"])
        yield {"type": "content", "text": "Hi"} if with_tools else "Hi"

    def count(_backend, _payload, turns, *_):
        messages.extend(turns)
        return 1, None, None

    backend.generate_chat_completion = generate
    backend.generate_chat_completion_with_tools = lambda **kw: generate(True, **kw)
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    monkeypatch.setattr(inference, "_count_chat_context_tokens", count)
    response = client.post(
        "/chat/" + endpoint,
        json = dict(
            messages = [_HELLO],
            enable_tools = True,
            enabled_tools = ["render_html"],
            live_replies = True,
            live_pages = "offline",
            stream = False,
        ),
    )
    assert response.status_code == 200, response.text
    assert _guide("offline") + "\n\n" + _SYSTEM in messages[0]["content"]


def test_the_guide_names_what_the_page_builder_styles():
    root = Path(__file__).parents[2] / "frontend/src/features/chat/live"
    builder = (root / "build-page.ts").read_text(encoding = "utf-8")
    classes = builder[builder.index("const CLASSES") : builder.index("const WHITE_PAGE")]
    styled = set(re.findall(r"^  (\w+):", classes, re.M))
    guide = _guide("offline")
    named = set(
        re.findall(r'"(\w+)"', guide[guide.index("These classes") : guide.index("<label>")])
    )
    assert named == styled
    colours = re.search(
        r"COLOR_NAMES = \[(.*?)\]", (root / "drawing-style.ts").read_text(encoding = "utf-8")
    )
    assert set(re.findall(r"var\(--(\w+)\)", guide)) == set(re.findall(r'"(\w+)"', colours[1]))


@pytest.fixture
def local(monkeypatch):
    model = SimpleNamespace(
        is_loaded = True, chat_template = _CHATML, chat_template_override = None, extra_args = []
    )
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: model)
    return model


def _local(system = "", guide = _GUIDE):
    return inference._apply_current_date_prompt(system, object(), guide = guide)


@pytest.mark.parametrize(
    "template, extra_args, sent, state",
    [
        (_CHATML, [], _DATED, "ready"),
        (_QWEN25_LIKE, [], f"{_DATED}\n\n{_OWN}", "ready"),
        (None, [], _DATED, "ready"),
        (_UNCOPYABLE, [], "", "needs_prompt"),
        (_CHATML, ["--chat-template", "chatml"], "", "needs_prompt"),
        (_REFUSES_SYSTEM, [], "", "unsupported"),
        (_DROPS_SYSTEM, [], "", "unsupported"),
    ],
)
def test_a_local_models_own_prompt_decides(local, template, extra_args, sent, state):
    local.chat_template, local.extra_args = template, extra_args
    assert inference._local_own_prompt(_DAY).state == state
    assert _local() == sent
    assert _local("Be terse.") == f"{_DATED}\n\nBe terse."


def test_without_the_field_a_prompt_is_unchanged(local, dates):
    for local.chat_template in (_CHATML, _QWEN25_LIKE, _UNCOPYABLE, _REFUSES_SYSTEM):
        for dates.on in (True, False):
            for system in ("", "Be terse."):
                assert _GUIDE not in _local(system, "")
    dates.on = True
    assert inference._prepend_current_date_to_messages([_HELLO]) == [
        {"role": "system", "content": _LINE},
        _HELLO,
    ]


_NO_PROMPT_TEMPLATE = "{{ .System }}{{ .Prompt }}"
_OWN_PROMPT_TEMPLATE = (
    "{{- if .System }}{{ .System }}{{ else }}You are a careful assistant.{{ end }}{{ .Prompt }}"
)


@pytest.mark.parametrize(
    "template, own",
    [
        (_NO_PROMPT_TEMPLATE, ""),
        (_OWN_PROMPT_TEMPLATE, None),
        (_OWN_PROMPT_TEMPLATE.replace("if .System", 'if ne .System ""'), None),
        (_OWN_PROMPT_TEMPLATE.replace("if .System", "if gt (len .System) 0"), None),
        (_OWN_PROMPT_TEMPLATE.replace("if .System", "if (.System)"), None),
        (
            _OWN_PROMPT_TEMPLATE.replace("{{ else }}", "{{ else if .Tools }}Use tools.{{ else }}"),
            None,
        ),
        ("{{ if not .Tools }}" + _OWN_PROMPT_TEMPLATE + "{{ end }}", None),
        ("{{ if .System }}{{ .System }}{{ else if .Tools }}Use tools.{{ end }}Answer:", ""),
        ("{{ if not (len .System) }}Use Spanish.{{ end }}", None),
        ('{{ or .System "Always answer in Spanish." }}{{ .Prompt }}', None),
        ('{{ $sys := (or (.System) "Keep it short.") }}{{ $sys }}', None),
        ("{{ or .System `Answer briefly.` }}", None),
        ("{{ $sys := .System }}{{ if $sys }}{{ $sys }}{{ else }}Use German.{{ end }}", None),
        ("{{ $a := .System }}{{ $b := $a }}{{ if not $b }}Use German.{{ end }}", None),
        ("{{ $sys := .System }}{{ if $sys }}{{ $sys }}{{ end }}", ""),
        ("{{ $missing := not .System }}{{ if $missing }}Help.{{ end }}", None),
        (
            '{{ $fallback := "Use French." }}{{ if .System }}{{ .System }}{{ else }}{{ $fallback }}{{ end }}',
            None,
        ),
        ('{{ $a := "Use French." }}{{ $b := $a }}{{ or .System $b }}', None),
        ('{{ $s := "Use French." }}{{ if .System }}{{ $s = .System }}{{ end }}{{ $s }}', None),
        ('{{ $sep := "<|end|>" }}{{ if not .System }}{{ $sep }}{{ end }}', ""),
        ("{{ if or .System .Tools }}{{ .System }}{{ end }}", ""),
        ("{{ if gt (len .System) 0 }}{{ .System }}{{ end }}", ""),
        ('{{ if ne "" $system }}{{ $system }}{{ else }}Keep it short.{{ end }}', None),
        ('{{ if eq "" .System }}Keep it short.{{ end }}', None),
        ('{{ if ne .System "" }}{{ .System }}{{ end }}{{ .Prompt }}', ""),
        ("{{ if .System }}{{ .System }}{{ else }}Be concise.{{ end }}{{ .Prompt }}", None),
        ("{{ if not .System }}日本語で答えて{{ end }}{{ .Prompt }}", None),
        ("{{ if not .System }}<|im_end|>{{ end }}{{ .Prompt }}", ""),
        ("{{ if not .System }}[INST] <<SYS>> <</SYS>> [/INST]{{ end }}", ""),
        ("{{ if not .System }}<Always answer in German.>{{ end }}", None),
        (
            "{{ if .System }}{{ .System }}{{ else }}[Always answer in German.]{{ end }}{{ .Prompt }}",
            None,
        ),
        ('{{ if ne (index .Messages 0).Role "system" }}You are a tutor.{{ end }}', None),
        (
            '{{ with index .Messages 0 }}{{ if ne .Role "system" }}Use German.{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ with .Messages }}{{ with index . 0 }}{{ $r := .Role }}{{ if eq $r "user" }}Use German.{{ end }}{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ with $m := index $.Messages 0 }}{{ if ne $m.Role "system" }}Use German.{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ with index .Messages 0 }}{{ .Content }}{{ end }}{{ range .Messages }}{{ if eq .Role "user" }}User: {{ .Content }}{{ end }}{{ end }}',
            "",
        ),
        ('{{ $m := .Messages }}{{ if ne (index $m 0).Role "system" }}Tutor.{{ end }}', None),
        (
            '{{ $m := $.Messages }}{{ $n := $m }}{{ if eq (index $n 0).Role "user" }}Tutor.{{ end }}',
            None,
        ),
        (
            '{{ $m := index .Messages 0 }}{{ if eq "system" $m.Role }}{{ $m.Content }}{{ else }}Help.{{ end }}',
            None,
        ),
        (
            '{{ $role := (index .Messages 0).Role }}{{ if eq $role "user" }}Use French.{{ end }}',
            None,
        ),
        ('{{ range .Messages }}{{ if eq .Role "user" }}User: {{ .Content }}{{ end }}{{ end }}', ""),
        (
            '{{ range $i, $m := .Messages }}{{ if and (eq $i 0) (ne $m.Role "system") }}Answer in German.{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ range $i, $m := .Messages }}{{ $first := eq $i 0 }}{{ if and $first (ne $m.Role "system") }}Answer in French.{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ range $i, $m := .Messages }}{{ $first := not $i }}{{ $user := eq $m.Role "user" }}{{ $default := and $first $user }}{{ if $default }}Help.{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ range $i, $m := .Messages }}{{ $user := eq $m.Role "user" }}{{ if $user }}User: {{ $m.Content }}{{ end }}{{ end }}',
            "",
        ),
        (
            '{{ range $n, $msg := $.Messages }}{{ if not $n }}{{ if eq .Role "user" }}Help.{{ end }}{{ end }}{{ end }}',
            None,
        ),
        (
            '{{ range $i, $m := .Messages }}{{ if eq $m.Role "user" }}User: {{ $m.Content }}{{ end }}{{ end }}',
            "",
        ),
        (
            '{{ if eq (index .Messages 0).Role "system" }}{{ (index .Messages 0).Content }}{{ end }}',
            "",
        ),
    ],
)
def test_an_ollama_template_says_if_the_model_has_its_own_prompt(template, own):
    assert _ollama_own_prompt({"template": template}) == own


@pytest.mark.parametrize("condition", [".Tools", "not .Tools"])
def test_ollama_defaults_follow_the_tools_on_each_request(monkeypatch, condition):
    from core.inference import external_provider as provider

    template = "{{ if " + condition + " }}" + _OWN_PROMPT_TEMPLATE + "{{ end }}"

    async def show(*args, **kwargs):
        return SimpleNamespace(raise_for_status = lambda: None, json = lambda: {"template": template})

    monkeypatch.setattr(provider, "_client", lambda: SimpleNamespace(post = show))
    monkeypatch.setattr(provider, "_served_prompts", {})
    client = provider.ExternalProviderClient("ollama", "http://127.0.0.1:11434", "")
    for tools in (False, True, False):
        own = asyncio.run(
            inference._connection_own_prompt(client, "ollama", "weather", _DAY, tools = tools)
        )
        assert own.state == ("needs_prompt" if tools == (condition == ".Tools") else "ready")


@pytest.mark.parametrize(
    "template",
    [
        "{{ " + " " * 100_000,
        "{{" * 50_000,
        '{{ "' + '\\"' * 50_000 + " }}",
        "{{ if ." + "system" * 20_000 + "! }}",
        "{{ if eq ." + "system" * 20_000 + " x }}",
        "{{ if .Tools }}" * 80_000,
    ],
    ids = ["spaces", "opens", "quotes", "name", "compare", "nested"],
)
def test_a_servers_malformed_template_is_read_without_a_stall(template):
    started = time.process_time()
    assert _ollama_own_prompt({"template": template}) == ""
    assert time.process_time() - started < 2


def test_a_model_that_is_taught_no_pages_keeps_the_tool_that_makes_them(monkeypatch):
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    for window, has_tool in ((4096, True), (8192, True), (16384, False)):
        payload = ChatCompletionRequest(
            messages = [_HELLO],
            enabled_tools = ["python", "render_html"],
            live_replies = True,
            live_pages = "offline",
        )
        fit_live_replies(payload, window)
        tools = asyncio.run(
            inference._select_request_tools(payload, tools_on = True, mcp_allowed = False)
        )
        assert ("render_html" in inference._catalog_names(tools)) is has_tool


@pytest.mark.parametrize("request_type", [ChatCompletionRequest, ChatCountTokensRequest])
@pytest.mark.parametrize("other", [[], ["python"], ["search_knowledge_base"]])
def test_a_template_override_keeps_the_last_page_tool(monkeypatch, local, request_type, other):
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    local.extra_args = ["--chat-template", "chatml"]
    payload = request_type(
        messages = [_HELLO],
        enabled_tools = ["render_html", *other],
        live_replies = True,
        live_pages = "offline",
    )
    tools = asyncio.run(
        inference._local_request_tools(
            payload, system_prompt = "", tools_on = True, mcp_allowed = False, engine = local
        )
    )
    names = inference._catalog_names(tools)
    assert ("render_html" in names) is ("python" not in other)
    guide = inference._live_guide_for(payload, None, tools)
    assert ("```html live" in guide) is ("python" in other)


@pytest.mark.parametrize(
    "template, system, has_tool",
    [
        (_CHATML, None, False),
        (_REFUSES_SYSTEM, None, True),
        (_REFUSES_SYSTEM, "", True),
        (_REFUSES_SYSTEM, "Be terse.", False),
    ],
)
def test_a_local_model_that_gets_no_guide_keeps_the_tool_that_makes_pages(
    monkeypatch, local, template, system, has_tool
):
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    local.chat_template = template
    turns = [{"role": "system", "content": system}] if system is not None else []
    payload = ChatCompletionRequest(
        messages = [*turns, _HELLO],
        enabled_tools = ["python", "render_html"],
        live_replies = True,
        live_pages = "offline",
    )
    tools = asyncio.run(
        inference._local_request_tools(
            payload, system_prompt = system or "", tools_on = True, mcp_allowed = False, engine = local
        )
    )
    assert ("render_html" in inference._catalog_names(tools)) is has_tool
