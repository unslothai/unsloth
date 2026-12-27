# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The live replies guide: which prompts it joins, and that no model loses its own prompt to it."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import routes.inference as inference
import utils.current_date_prompt_settings as date_settings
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
