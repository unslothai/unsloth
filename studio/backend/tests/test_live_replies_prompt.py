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
from pydantic import ValidationError

import routes.inference as inference
import utils.current_date_prompt_settings as date_settings
from core.inference import external_provider
from models.inference import ChatCompletionRequest, ChatCountTokensRequest
from utils.live_replies_prompt import PYTHON_PAGE, fit_live_replies, live_replies_prompt

from .test_current_date_prompt_settings import (
    _CHATML,
    _DAY,
    _DROPS_SYSTEM,
    _HELLO,
    _LINE,
    _QWEN25_LIKE,
    _REFUSES_SYSTEM,
)

_PYTHON_LINE = PYTHON_PAGE


def _guide(pages = None, python = False) -> str:
    return live_replies_prompt(SimpleNamespace(live_replies = True, live_pages = pages), python)


_GUIDE = _guide()
_GUIDES = [_GUIDE, *(_guide(word, python) for word in ("offline", "network") for python in (0, 1))]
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
    for cache in ("_served_prompts", "_served_templates", "_served_engines", "_served_ollama"):
        monkeypatch.setattr(external_provider, cache, {})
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


def test_the_guide_teaches_only_what_the_chat_can_show():
    drawings, offline, network = _guide(), _guide("offline"), _guide("network")
    assert _guide(python = True) == drawings
    for guide in _GUIDES:
        assert "{libraries}" not in guide
        assert guide.count("```svg live\n") == 4
        assert len(re.findall(r"^```", guide, re.M)) % 2 == 0
    assert not re.search(r"html live|# Pages|and pages|ask\(|localStorage|click", drawings)
    assert offline.count("```html live\n") == 1
    assert "Only these libraries load" in offline and "CDN" not in offline
    assert "others load from a CDN" in network
    for word, guide in (("offline", offline), ("network", network)):
        assert _guide(word, python = True) == f"{guide}\n{_PYTHON_LINE}"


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


_with_windows = pytest.mark.parametrize(
    "window, guide, state",
    [
        pytest.param(4096, "", "needs_context", id = "none"),
        pytest.param(8192, _GUIDE, "ready", id = "drawings"),
        pytest.param(16384, _guide("offline"), "ready", id = "pages"),
        pytest.param(None, _guide("offline"), "ready", id = "unknown"),
    ],
)


@_with_windows
def test_a_loaded_models_window_decides_alike_everywhere(monkeypatch, window, guide, state):
    seen = []

    def generate(messages, **_kwargs):
        seen.append(messages)
        yield "ok"

    def count(messages, *_args, **_kwargs):
        seen.append(messages)
        return 1

    model = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = False,
        supports_reasoning = False,
        reasoning_always_on = False,
        _is_audio = False,
        model_identifier = "m",
        context_length = window,
        chat_template = _CHATML,
        chat_template_override = None,
        extra_args = [],
        generate_chat_completion = generate,
        count_chat_tokens = count,
        _request_reasoning_kwargs = lambda *_args: {},
    )
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: model)
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda _model: True)
    fields = dict(model = "m", messages = [_HELLO], live_replies = True, live_pages = "offline")
    chat = ChatCompletionRequest(**fields)
    asyncio.run(
        inference.produce_openai_chat_completions(
            chat, _http_request(), "t", cancel_on_disconnect = False
        )
    )
    counted = ChatCountTokensRequest(**fields)
    asyncio.run(inference.chat_count_tokens(counted, "t", _http_request(), False))
    expected = {"role": "system", "content": "\n\n".join(filter(None, (_LINE, guide)))}
    assert seen and all(messages == [expected, _HELLO] for messages in seen)
    assert _state(None, provider_id = None) == state


@pytest.mark.parametrize("field", ["max_model_len", "context_length"])
@_with_windows
def test_a_connected_models_window_decides_alike(server, window, guide, state, field):
    server.routes["/v1/models"] = {"data": [{"id": "m", field: window}, {"id": "other"}]}
    assert _state(server, "custom") == state
    [system, _] = _ask(server, "custom", live_pages = "offline")
    assert system["content"] == "\n\n".join(filter(None, (_LINE, guide)))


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
