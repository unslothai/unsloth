# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The live replies guide: which prompts it joins, and that no model loses its own prompt to it."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import routes.inference as inference
import utils.current_date_prompt_settings as date_settings
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import external_provider, orchestrator
from models.inference import ChatCompletionRequest, ChatCountTokensRequest
from utils.live_replies_prompt import PYTHON_PAGE, is_live_replies_prompt, live_replies_prompt

from .llama_backend_double import FakeLlamaCppBackend
from .test_managed_engine_tools import native, route_test, run
from .test_sf_client_tools_passthrough import _llama_stub
from .test_current_date_prompt_settings import (
    _CHATML,
    _DAY,
    _DROPS_SYSTEM,
    _EXCHANGE,
    _GEMMA3,
    _HELLO,
    _LINE,
    _LLAMA32,
    _QWEN25_LIKE,
    _QWEN3,
    _REFUSES_SYSTEM,
    _Tokenizer,
)

_PYTHON_LINE = PYTHON_PAGE


def _guide(pages = None, python = False) -> str:
    return live_replies_prompt(SimpleNamespace(live_replies = True, live_pages = pages), python)


_GUIDE = _guide()
_GUIDES = [_GUIDE, *(_guide(word, python) for word in ("offline", "network") for python in (0, 1))]
_OWN = "You are Qwen, a helpful assistant."
# Its default holds a control token, so it can't be replayed as text.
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
    for cache in ("_served_prompts", "_served_templates", "_served_engines", "_served_ollama"):
        monkeypatch.setattr(external_provider, cache, {})
    return setting


@pytest.mark.parametrize("request_type", [ChatCompletionRequest, ChatCountTokensRequest])
def test_only_a_request_with_the_field_gets_the_guide(request_type):
    for value, expected in ((None, ""), (False, ""), (True, _GUIDE)):
        assert live_replies_prompt(request_type(messages = [_HELLO], live_replies = value)) == expected
    assert live_replies_prompt(request_type(messages = [_HELLO])) == ""
    # Pages come with live replies, not instead of them.
    alone = request_type(messages = [_HELLO], live_pages = "offline")
    assert live_replies_prompt(alone, python = True) == ""
    with pytest.raises(ValidationError):
        request_type(messages = [_HELLO], live_replies = True, live_pages = "yes")


def test_the_guide_teaches_only_what_the_chat_can_show():
    drawings, offline, network = _guide(), _guide("offline"), _guide("network")
    assert _guide(python = True) == drawings
    for guide in _GUIDES:
        assert "{libraries}" not in guide
        assert guide.count("```svg live\n") == 4
        # Each example is closed, or what follows would read as a part of it.
        assert len(re.findall(r"^```", guide, re.M)) % 2 == 0
    # Without pages, nothing may lead the model to write one.
    assert not re.search(r"html live|# Pages|and pages|ask\(|localStorage|click", drawings)
    assert offline.count("```html live\n") == 1
    assert "Only these libraries load" in offline and "CDN" not in offline
    assert "others load from a CDN" in network
    for word, guide in (("offline", offline), ("network", network)):
        assert _guide(word, python = True) == f"{guide}\n{_PYTHON_LINE}"


def test_a_whole_website_goes_beside_the_chat_and_never_into_the_reply():
    for guide in _GUIDES:
        routes = guide[guide.index("## Which block") : guide.index("## Look")].splitlines()
        site = [line for line in routes if line.startswith("- A whole website")]
        # Without pages the model has no live block that could take one.
        assert len(site) == ("```html live\n" in guide)
        for line in site:
            assert "never a live block" in line
            assert "one .html file" in line and "a normal ```html block" in line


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


def test_the_guide_names_what_studio_lays_out():
    layout = Path(__file__).parents[2] / "frontend/src/features/chat/live/drawing-layout.ts"
    text = layout.read_text(encoding = "utf-8")
    named = re.search(r"= \[((?:\"\w+\", )+\"\w+\")\]\.map\(named\)", text)
    kinds = re.search(r"\(sequence\|[\w|]+\)", text)
    for guide in _GUIDES:
        for element in ("box", *re.findall(r"\w+", named[1])):
            assert f"<{element} " in guide
        for kind in re.findall(r"\w+", kinds[0]):
            assert f'<svg class="{kind}' in guide
        for shape in re.search(r'type Shape = "box" \| (.*);', text)[1].split(" | "):
            assert f"shape={shape}" in guide


@pytest.mark.parametrize("guide", _GUIDES)
def test_a_guide_is_known_only_when_it_stands_alone(guide):
    assert is_live_replies_prompt(guide)
    for text in ("", _LINE, f"{_LINE}\n\n{guide}", f"{guide}\n\nBe terse.", guide[:-1]):
        assert not is_live_replies_prompt(text)


# Local models


@pytest.fixture
def local(monkeypatch):
    model = SimpleNamespace(
        is_loaded = True, chat_template = _CHATML, chat_template_override = None, extra_args = []
    )
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: model)
    return model


def _local(
    system = "",
    guide = _GUIDE,
    **kwargs,
):
    return inference._apply_current_date_prompt(system, object(), guide = guide, **kwargs)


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


@pytest.mark.parametrize("tools", [False, True])
def test_an_engine_studio_runs_needs_a_prompt(monkeypatch, local, tools):
    local.is_loaded = False
    info = {"engine": "vllm", "chat_template_info": {"template": _CHATML}}
    backend = SimpleNamespace(active_model_name = "served", models = {"served": info})
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: backend)
    assert _local(tools = tools, template_default = not tools) == ""
    assert _local("Be terse.", tools = tools) == f"{_DATED}\n\nBe terse."
    assert inference._local_own_prompt(_DAY).state == "needs_prompt"


@pytest.mark.parametrize(
    "template, extra_args, sent",
    [
        (_QWEN25_LIKE, [], _DATED),
        (_UNCOPYABLE, [], _DATED),
        (_CHATML, ["--chat-template", "chatml"], _DATED),
        (_REFUSES_SYSTEM, [], ""),
    ],
)
def test_a_tool_run_gets_the_guide_unless_no_system_prompt_fits(local, template, extra_args, sent):
    local.chat_template, local.extra_args = template, extra_args
    assert _local(tools = True, template_default = False, include_api_key = True) == sent


def test_the_guide_does_not_wait_for_the_date(monkeypatch, local, dates):
    local.chat_template = _QWEN25_LIKE
    assert _local(f"{_LINE}\n\nBe terse.") == f"{_GUIDE}\n\n{_LINE}\n\nBe terse."
    monkeypatch.setattr(inference, "_request_has_api_key", lambda _request: True)
    assert _local() == f"{_GUIDE}\n\n{_OWN}"
    monkeypatch.setattr(inference, "_request_has_api_key", lambda _request: False)
    dates.on = False
    assert _local() == f"{_GUIDE}\n\n{_OWN}"
    assert _local("Be terse.") == f"{_GUIDE}\n\nBe terse."
    local.chat_template, dates.on = _LLAMA32, True
    # Llama 3.2 writes the date itself.
    assert _local() == _GUIDE
    assert _local("Be terse.") == f"{_GUIDE}\n\nBe terse."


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


def test_the_default_prompt_of_the_transcriber_gets_no_guide(local):
    text = inference._audio_input_system_prompt("", object())
    assert text == f"{_LINE}\n\n{inference._AUDIO_INPUT_SYSTEM_PROMPT}"


# Gemma 3 reads a date in its system prompt as part of the user's question


@pytest.mark.parametrize("parts", [False, True])
@pytest.mark.parametrize("guide", _GUIDES)
def test_gemma3_keeps_its_date_fix_beside_the_guide(local, dates, parts, guide):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    local.chat_template = _GEMMA3
    prompt = apply_chat_template_for_generation(
        _Tokenizer(_GEMMA3), [{"role": "system", "content": _local(guide = guide)}, _HELLO]
    )
    assert f"user\n{guide}\n\nToday's date is 2026-10-04.<end_of_turn>" in prompt
    assert _LINE not in prompt

    def content(text):
        return [{"type": "text", "text": text}] if parts else text

    move = date_settings.date_as_own_turns
    turn = {"role": "system", "content": content(f"{_LINE}\n\n{guide}")}
    assert move([turn, _HELLO], _GEMMA3) == [
        {"role": "system", "content": content(guide)},
        *({**said, "content": content(said["content"])} for said in _EXCHANGE),
        _HELLO,
    ]
    for text in (guide, f"{_LINE}\n\n{guide}\n\nBe terse."):
        kept = [{"role": "system", "content": content(text)}, _HELLO]
        assert move(kept, _GEMMA3) is kept
    dated = [turn, _HELLO]
    assert move(dated, _QWEN3) is dated


# Connections


class _Server(BaseHTTPRequestHandler):
    routes: dict = {}
    sent: list = []

    def log_message(self, *args):
        pass

    def _reply(
        self,
        status,
        body,
        content_type = "application/json",
    ):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _answer(self):
        body = self.routes.get(self.path.split("?")[0])
        self._reply(404 if body is None else 200, json.dumps(body or {}).encode())

    do_GET = _answer

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            return self._answer()
        self.sent.append(request)
        self._reply(
            200,
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n",
            "text/event-stream",
        )


@pytest.fixture
def server(monkeypatch):
    from auth import authentication
    from storage import providers_db

    monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda _: False)
    for cache in ("_served_windows", "_listed_windows", "_ollama_last_windows"):
        monkeypatch.setattr(external_provider, cache, {})
    handler = type("Handler", (_Server,), {"routes": {}, "sent": []})
    running = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target = running.serve_forever, daemon = True).start()
    handler.url = f"http://127.0.0.1:{running.server_address[1]}/v1"
    handler.row = dict(id = "conn", is_enabled = True, models = ["m"], base_url = handler.url)
    monkeypatch.setattr(
        providers_db, "get_provider", lambda id: dict(handler.row) if id == "conn" else None
    )
    yield handler
    running.shutdown()
    running.server_close()


def _http_request():
    from starlette.requests import Request

    async def receive():
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}
    return Request({**scope, "query_string": b"", "client": ("127.0.0.1", 1)}, receive)


def _ask(
    server,
    provider_type,
    messages = (_HELLO,),
    **fields,
):
    """The messages the server gets for a chat over this connection."""
    payload = ChatCompletionRequest(
        **{
            "model": "m",
            "stream": True,
            "provider_type": provider_type,
            "provider_base_url": server.url,
            "messages": list(messages),
            "live_replies": True,
            **fields,
        }
    )

    async def chat():
        response = await inference.produce_openai_chat_completions(
            payload, _http_request(), "t", cancel_on_disconnect = False
        )
        async for _ in response.body_iterator:
            pass

    asyncio.run(chat())
    return server.sent[-1]["messages"]


def _state(
    server,
    provider_type = None,
    model = "m",
    provider_id = "conn",
    tools = False,
):
    if provider_type:
        server.row["provider_type"] = provider_type
    response = asyncio.run(
        inference.get_live_replies_state(
            model = model,
            provider_id = provider_id,
            tools = tools,
            current_subject = "t",
            request = _http_request(),
        )
    )
    return response.state


_OLLAMA = {"/api/version": {"version": "0.21.0"}}
_NO_PROMPT_TEMPLATE = "{{ .System }}{{ .Prompt }}"


def _show(
    system = None,
    template = _NO_PROMPT_TEMPLATE,
    **more,
):
    return {"/api/show": {"template": template, **({"system": system} if system else {}), **more}}


@pytest.mark.parametrize(
    "provider_type, routes, own, state",
    [
        ("ollama", _show(_OWN), _OWN, "ready"),
        ("ollama", _show(), "", "ready"),
        ("ollama", {}, None, "needs_prompt"),
        ("ollama", _show(renderer = "olmo3"), None, "needs_prompt"),
        ("custom", {**_OLLAMA, **_show(_OWN)}, _OWN, "ready"),
        ("custom", _OLLAMA, None, "needs_prompt"),
        ("custom", {}, "", "ready"),
        ("custom", {"/props": {"chat_template": _QWEN25_LIKE}}, _OWN, "ready"),
        ("llama_cpp", {"/props": {"chat_template": _QWEN25_LIKE}}, _OWN, "ready"),
        ("llama_cpp", {"/props": {"chat_template": _UNCOPYABLE}}, None, "needs_prompt"),
        ("llama_cpp", {"/props": {"chat_template": _REFUSES_SYSTEM}}, None, "unsupported"),
        ("llama_cpp", {}, None, "needs_prompt"),
        ("vllm", {"/tokenizer_info": {"chat_template": _QWEN25_LIKE}}, _OWN, "ready"),
        ("vllm", {"/tokenizer_info": {"chat_template": _REFUSES_SYSTEM}}, None, "unsupported"),
        ("vllm", {}, None, "needs_prompt"),
        ("unsloth_studio", {}, "", "ready"),
    ],
)
def test_a_connected_models_own_prompt_decides(server, provider_type, routes, own, state):
    server.routes.update(routes)
    assert _state(server, provider_type) == state
    messages = _ask(server, provider_type)
    if own is None:
        assert messages == [_HELLO]
    else:
        text = "\n\n".join(filter(None, (_DATED, own)))
        assert messages == [{"role": "system", "content": text}, _HELLO]
    assert _ask(server, provider_type, [{"role": "system", "content": "Be terse."}, _HELLO]) == [
        {"role": "system", "content": f"{_DATED}\n\nBe terse."},
        _HELLO,
    ]


def test_a_cloud_model_is_ready_without_asking_it(server):
    assert _state(server, "openai") == _state(server, "anthropic") == "ready"
    server.row["is_enabled"] = False
    for fields in ({}, {"model": "other"}, {"provider_id": "gone"}):
        with pytest.raises(HTTPException) as refused:
            _state(server, **fields)
        assert refused.value.status_code == 404
        server.row["is_enabled"] = True


@pytest.mark.parametrize("provider_type, routes", [("ollama", _show(_OWN)), ("vllm", {})])
def test_a_connection_without_the_field_keeps_todays_chat(server, provider_type, routes):
    server.routes.update(routes)
    assert _ask(server, provider_type, live_replies = None) == [_HELLO]


def test_a_connection_gets_the_guide_when_the_date_is_off(server, dates):
    dates.on = False
    server.routes.update(_show(_OWN))
    assert _ask(server, "ollama")[0]["content"] == f"{_GUIDE}\n\n{_OWN}"
    server.routes["/props"] = {"chat_template": _REFUSES_SYSTEM}
    assert _ask(server, "llama_cpp") == [_HELLO]


def test_an_ollama_prompt_read_once_outlives_a_failed_read(server, monkeypatch):
    client = external_provider.ExternalProviderClient("ollama", server.url, "")

    def read():
        for key, (_, prompt) in external_provider._served_prompts.items():
            external_provider._served_prompts[key] = (0, prompt)
        return asyncio.run(client.own_system_prompt("m"))

    assert read() is None
    server.routes.update(_show(_OWN))
    assert read() == _OWN
    for routes in ({}, {"/api/show": {"error": "try again"}}, {"/api/show": ["m"]}):
        server.routes.clear()
        server.routes.update(routes)
        assert read() == _OWN
    monkeypatch.setattr(client, "base_url", "http://127.0.0.1:9/v1")
    assert read() is None


@pytest.mark.parametrize(
    "template, told",
    [
        # Ministral 3
        (
            '{{- $hasSystemPrompt := false }}{{- range .Messages }}{{- if eq .Role "system" }}'
            "{{- $hasSystemPrompt = true }}{{ end }}{{ end }}"
            "{{- if not $hasSystemPrompt }}[SYSTEM_PROMPT]You are Ministral, a model by Mistral."
            "[/SYSTEM_PROMPT]{{ end }}",
            False,
        ),
        # Granite 3.3
        (
            '{{- if eq $system "" }}{{- $system = "Knowledge Cutoff Date: April 2024." }}{{ end }}',
            False,
        ),
        ("{{ if .System }}{{ .System }}{{ else }}You are a helpful assistant.{{ end }}", False),
        ("{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>{{ end }}{{ .Prompt }}", True),
        # Phi-4 mini writes this for its tools, with or without a system prompt.
        (
            "{{ if .Tools }}{{ if not .System }}You are a helpful assistant with some tools."
            "{{ end }}{{ end }}{{ .Prompt }}",
            True,
        ),
        ("{{ if .System }}{{ .System }}{{ end }}Answer the question below. {{ .Prompt }}", True),
        (None, True),
    ],
)
def test_a_prompt_that_ollama_writes_in_its_template_is_not_shared(template, told):
    told_prompt = external_provider._ollama_own_prompt({"template": template})
    assert told_prompt == ("" if told else None)


def _tool(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}},
    }


_SEARCH = _tool("web_search")
_select_request_tools = inference._select_request_tools


def _offer(monkeypatch, *names):
    async def select(payload, **_kwargs):
        return [_tool(name) for name in names]

    monkeypatch.setattr(inference, "_select_request_tools", select)


@pytest.mark.parametrize("nudge", ["", "Use the tools."])
@pytest.mark.parametrize(
    "provider_type, routes, guided",
    [
        ("ollama", _show(_OWN), True),
        ("vllm", {}, True),
        ("llama_cpp", {"/props": {"chat_template": _REFUSES_SYSTEM}}, False),
    ],
)
def test_a_tool_run_over_a_connection_displaces_the_prompt_only_with_a_nudge(
    server, monkeypatch, provider_type, routes, guided, nudge
):
    _offer(monkeypatch, "web_search")
    monkeypatch.setattr(inference, "_effective_enable_tools", lambda _payload: True)
    monkeypatch.setattr(inference, "_build_tool_action_nudge", lambda **_kwargs: nudge)
    server.routes.update(routes)
    messages = _ask(
        server,
        provider_type,
        enable_tools = True,
        enabled_tools = ["web_search"],
        permission_mode = "off",
    )
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    if nudge:
        assert system.count(_GUIDE) == int(guided)
        assert system.endswith(nudge) and _OWN not in system
        state = _state(server, provider_type, tools = True)
        assert state == ("ready" if guided else "unsupported")
    elif provider_type == "ollama":
        assert system == f"{_DATED}\n\n{_OWN}"
    else:
        assert _GUIDE not in system


@pytest.mark.parametrize(
    "tool, via_key, taught",
    [("python", False, True), ("python", True, False), ("terminal", False, False)],
)
def test_a_connection_learns_about_studios_python(server, monkeypatch, tool, via_key, taught):
    _offer(monkeypatch, tool)
    monkeypatch.setattr(inference, "_effective_enable_tools", lambda _payload: True)
    monkeypatch.setattr(inference, "_request_used_api_key", lambda _request: via_key)
    fields = {"enable_tools": True, "enabled_tools": [tool], "permission_mode": "off"}
    for word in ("offline", "network"):
        system = _ask(server, "custom", live_pages = word, **fields)[0]["content"]
        assert _guide(word, python = taught) in system
        assert system.count(_PYTHON_LINE) == int(taught)
    assert _PYTHON_LINE not in _ask(server, "custom", **fields)[0]["content"]


def test_a_checkpoint_in_a_long_chat_carries_the_guide_once():
    summary = [{"role": "system", "content": "Earlier: we talked about cats."}, _HELLO]
    fitted = inference._date_a_fitted_system_turn(summary, object(), False, _GUIDE)
    assert fitted[0]["content"] == f"{_DATED}\n\n{summary[0]['content']}"
    assert inference._date_a_fitted_system_turn(fitted, object(), False, _GUIDE) == fitted
    assert inference._date_a_fitted_system_turn([_HELLO], object(), False, _GUIDE) == [_HELLO]


# The token count and the chat, over HTTP


class _Gguf(FakeLlamaCppBackend):
    supports_tools = True
    context_length = 8192
    chat_template = _QWEN25_LIKE
    chat_template_override = None
    extra_args = None

    def __init__(self):
        self.sent, self.counted, self.tools = [], [], []

    def _request_reasoning_kwargs(self, *_args, **_kwargs):
        return {}

    def generate_chat_completion(self, **kwargs):
        self.sent.append(kwargs["messages"])
        yield "ok"

    def generate_chat_completion_with_tools(self, **kwargs):
        self.sent.append(kwargs["messages"])
        self.tools.append(inference._catalog_names(kwargs["tools"]))
        yield {"type": "content", "text": "ok"}
        yield {"type": "metadata", "usage": {}, "timings": {}, "finish_reason": "stop"}

    def count_chat_tokens(
        self,
        messages,
        _system = None,
        tools = None,
        **_kwargs,
    ):
        self.counted.append(messages)
        self.tools.append(inference._catalog_names(tools))
        return 7


class _Mlx:
    active_model_name = "mlx/model"

    def __init__(self):
        self.sent, self.counted, self.tools = [], [], []
        info = {"template": _QWEN25_LIKE}
        self.models = {
            "mlx/model": {
                "is_mlx": True,
                "is_vision": False,
                "is_audio": False,
                "context_length": 8192,
                "chat_template_info": info,
            }
        }

    @staticmethod
    def _with_system(messages, system):
        return [{"role": "system", "content": system}, *messages] if system else list(messages)

    def generate_chat_response(
        self,
        *,
        messages,
        system_prompt = "",
        **_kwargs,
    ):
        self.sent.append(self._with_system(messages, system_prompt))
        yield "ok"

    def generate_chat_completion_with_tools(
        self,
        *,
        messages,
        tools,
        system_prompt = "",
        **_kwargs,
    ):
        self.sent.append(self._with_system(messages, system_prompt))
        self.tools.append(inference._catalog_names(tools))
        yield {"type": "content", "text": "ok"}
        yield {"type": "metadata", "usage": {}, "timings": {}, "finish_reason": "stop"}

    def count_chat_tokens(
        self,
        messages,
        system_prompt = "",
        tools = None,
        **_kwargs,
    ):
        self.counted.append(self._with_system(messages, system_prompt))
        self.tools.append(inference._catalog_names(tools))
        return 7, "mlx/model"

    def reset_generation_state(self, *_args):
        pass


@pytest.fixture(params = [_Gguf, _Mlx], ids = ["gguf", "mlx"])
def served(request, monkeypatch):
    from state.tool_policy import reset_tool_policy

    reset_tool_policy()
    backend = request.param()
    gguf = backend if request.param is _Gguf else _llama_stub()
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: gguf)
    monkeypatch.setattr(inference, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inference,
        "_detect_safetensors_features",
        lambda *_args, **_kwargs: {"supports_tools": True, "supports_reasoning": False},
    )

    _offer(monkeypatch, "web_search")
    app = FastAPI()
    app.include_router(inference.router)
    app.include_router(inference.studio_router)
    app.dependency_overrides[get_current_subject] = lambda: "t"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def prompts(**fields):
        """What the chat sends the model, and what the count prices for the same chat."""
        body = {"messages": [_HELLO], "live_replies": True, **fields}
        for path in ("/chat/completions", "/chat/count_tokens"):
            response = client.post(path, json = body)
            assert response.status_code == 200, response.text
        return backend.sent[-1], backend.counted[-1]

    return SimpleNamespace(backend = backend, client = client, prompts = prompts)


_TOOLS = {"enable_tools": True, "enabled_tools": ["web_search"], "permission_mode": "off"}


@pytest.mark.parametrize("tools", [{}, _TOOLS], ids = ["plain", "tools"])
@pytest.mark.parametrize("system", ["", "Be terse."])
@pytest.mark.parametrize("live", [True, None])
def test_the_count_prices_the_prompt_the_chat_sends(served, tools, system, live):
    messages = [*([{"role": "system", "content": system}] if system else []), _HELLO]
    sent, counted = served.prompts(messages = messages, live_replies = live, **tools)
    assert sent == counted
    text = sent[0]["content"]
    assert text.count(_GUIDE) == (1 if live else 0)
    assert text.startswith(_DATED if live else _LINE)
    if system or not tools:
        assert (system or _OWN) in text


@pytest.mark.parametrize("pages", [None, "offline", "network"])
@pytest.mark.parametrize("tool", ["python", "web_search"])
@pytest.mark.parametrize("via_key", [False, True])
def test_the_count_prices_the_line_about_python(served, monkeypatch, pages, tool, via_key):
    _offer(monkeypatch, tool)
    monkeypatch.setattr(inference, "_request_used_api_key", lambda _request: via_key)
    fields = {**_TOOLS, "enabled_tools": [tool]}
    sent, counted = served.prompts(live_pages = pages, **fields)
    assert sent == counted
    # A page saved for another Unsloth machine would stay on this one.
    taught = pages is not None and tool == "python" and not via_key
    text = sent[0]["content"]
    assert text.startswith(f"{_LINE}\n\n{_guide(pages, python = taught)}")
    assert text.count(_PYTHON_LINE) == int(taught)


def test_live_pages_take_the_place_of_render_html(served, monkeypatch):
    monkeypatch.setattr(inference, "_select_request_tools", _select_request_tools)
    tools = {**_TOOLS, "enabled_tools": ["python", "render_html"]}
    offered = []
    for fields in ({}, {"live_pages": "offline"}, {"live_replies": None, "live_pages": "offline"}):
        served.prompts(**fields, **tools)
        chat, count = served.backend.tools[-2:]
        assert chat == count
        offered.append(sorted(chat))
    assert offered == [["python", "render_html"], ["python"], ["python", "render_html"]]


@pytest.mark.parametrize("system", ["", "Be terse."])
@pytest.mark.parametrize(
    "pages, via_key, taught",
    [("offline", False, True), ("offline", True, False), (None, False, False)],
)
def test_an_engine_studio_runs_learns_about_python_with_its_tools(
    native, monkeypatch, system, pages, via_key, taught
):
    from core.inference import studio_tool_loop

    backend, requests = native
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: backend)
    monkeypatch.setattr(studio_tool_loop, "execute_tool", lambda *_args, **_kwargs: "3973")
    monkeypatch.setattr(inference, "_request_used_api_key", lambda _request: via_key)
    messages = [*([{"role": "system", "content": system}] if system else []), _HELLO]
    run(
        route_test._request(
            messages = messages,
            live_replies = True,
            live_pages = pages,
            enable_tools = True,
            enabled_tools = ["python"],
            permission_mode = "off",
            max_tool_calls_per_message = 1,
        )
    )
    text = requests[0]["messages"][0]["content"]
    # Without a system prompt to go in front of, such a model gets no guide.
    assert text.count(_guide(pages)) == int(bool(system))
    assert text.count(_PYTHON_LINE) == int(bool(system) and taught)
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda _model: True)
    assert _state(None, provider_id = None, tools = True) == "needs_prompt"


@pytest.mark.parametrize("template, state", [(_CHATML, "ready"), (_UNCOPYABLE, "needs_prompt")])
def test_the_panel_is_told_what_the_chat_does(served, monkeypatch, template, state):
    if isinstance(served.backend, _Gguf):
        served.backend.chat_template = template
    else:
        served.backend.models["mlx/model"]["chat_template_info"]["template"] = template
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda model: model == "loaded")
    answer = served.client.get("/live-replies-state", params = {"model": "loaded"})
    assert (answer.status_code, answer.json()) == (200, {"state": state})
    sent, _ = served.prompts()
    assert any(_GUIDE in turn["content"] for turn in sent) == (state == "ready")
    # The text about Studio's tools displaces the model's own prompt with or without the guide.
    answer = served.client.get("/live-replies-state", params = {"model": "loaded", "tools": True})
    assert answer.json() == {"state": "ready"}
    sent, _ = served.prompts(**_TOOLS)
    assert _GUIDE in sent[0]["content"]
    assert served.client.get("/live-replies-state", params = {"model": "x"}).status_code == 404
    # A model on the AMD NPU is served by Lemonade, which doesn't share its prompt.
    monkeypatch.setattr(inference, "_resident_npu_model", lambda: object())
    answer = served.client.get("/live-replies-state", params = {"model": "loaded"})
    assert answer.json() == {"state": "needs_prompt"}


@pytest.mark.parametrize("served", [_Gguf], indirect = True)
@pytest.mark.parametrize(
    "template, state", [(_UNCOPYABLE, "ready"), (_REFUSES_SYSTEM, "unsupported")]
)
def test_the_guide_goes_in_front_of_the_prompt_in_a_modelfile(served, monkeypatch, template, state):
    served.backend.chat_template = template
    monkeypatch.setattr(inference, "_resident_ollama_system_prompt", lambda _backend: "Be Bob.")
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda _model: True)
    answer = served.client.get("/live-replies-state", params = {"model": "loaded"})
    assert answer.json() == {"state": state}
    sent, counted = served.prompts()
    assert sent == counted
    assert sent[0]["content"] == f"{_DATED}\n\nBe Bob."


@pytest.mark.parametrize("served", [_Mlx], indirect = True)
def test_the_guide_is_not_sent_with_a_recording(served, monkeypatch):
    import numpy as np

    heard = {}

    def listen(**kwargs):
        heard.update(kwargs)
        yield "ok"

    served.backend.models["mlx/model"]["has_audio_input"] = True
    monkeypatch.setattr(served.backend, "generate_audio_input_response", listen, raising = False)
    monkeypatch.setattr(inference, "_decode_audio_clips", lambda _clips: [np.zeros(160)])
    response = served.client.post(
        "/chat/completions",
        json = {"messages": [_HELLO], "audio_base64": "QUFB", "live_replies": True},
    )
    assert response.status_code == 200, response.text
    assert heard and _GUIDE not in heard["system_prompt"]
