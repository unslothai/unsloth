# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 Mini thinks even at effort "none", so llama-server launches with a template that opens the answer there.
Not with tools: the model then says that it can call one instead of calling it."""

import json
import sys
from pathlib import Path

import pytest
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.chat_template_helpers import (  # noqa: E402
    open_inkling_answer_without_thinking,
)

FAMILIES = json.loads((_BACKEND / "tests/fixtures/chat_template_families.json").read_text())
HEADER = "<|message_model|>"
OPENED = HEADER + "<|content_text|>"
REPO = FAMILIES["unsloth/Inkling-2-Mini"]["chat_template"]
# The GGUF files carry the same template without the generation prefix.
NATIVE = REPO[: REPO.rindex("{%- if add_generation_prompt")]
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
]
USER = {"role": "user", "content": "Hi"}
CALL = {
    "role": "assistant",
    "tool_calls": [
        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
    ],
}
RESULT = {"role": "tool", "name": "get_weather", "content": "4 C"}


class _Generation(Extension):
    """The {% generation %} tag of transformers and llama.cpp: renders its body."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle = True)


def _raise(message):
    raise ValueError(message)


def _render(template, messages, **kwargs):
    env = ImmutableSandboxedEnvironment(extensions = [_Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, ensure_ascii = False, **kw)
    env.globals["raise_exception"] = _raise
    kwargs.setdefault("add_generation_prompt", True)
    return env.from_string(template).render(messages = messages, **kwargs)


def _backend(template = NATIVE, override = None):
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._chat_template = template
    backend._chat_template_override = override
    backend._model_identifier = "unsloth/Inkling-2-Mini-GGUF"
    backend._architecture = "inkling2_loop"
    flags = llama_cpp.detect_reasoning_flags(override or template, backend._model_identifier)
    for name in ("supports_reasoning", "reasoning_style", "reasoning_always_on"):
        setattr(backend, "_" + name, flags[name])
    backend._supports_preserve_thinking = flags["supports_preserve_thinking"]
    backend._reasoning_effort_levels = flags.get("reasoning_effort_levels", [])
    return backend


LAUNCHED = _backend()._effective_chat_template(None)


def test_both_published_templates_render_the_same_opened_prompt():
    assert _render(REPO, [USER]) == _render(NATIVE, [USER]) + HEADER
    launched = _backend(REPO)._effective_chat_template(None)
    for messages, kwargs in (([USER], {}), ([USER, CALL, RESULT], {"tools": TOOLS})):
        off = _render(launched, messages, reasoning_effort = "none", **kwargs)
        assert off == _render(LAUNCHED, messages, reasoning_effort = "none", **kwargs) + (
            HEADER if kwargs else ""
        )
        on = _render(launched, messages, reasoning_effort = "high", **kwargs)
        assert on == _render(REPO, messages, reasoning_effort = "high", **kwargs)


@pytest.mark.parametrize(
    "messages",
    [
        [USER],
        [{"role": "system", "content": "Answer in JSON."}, USER],
        [USER, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "More"}],
        # A turn after a tool result, sent without the tools: the answer comes next.
        [USER, CALL, RESULT],
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is it?"}]}],
        [{"role": "user", "content": "<__media__>What is it?"}],
    ],
    ids = ["one turn", "json", "two turns", "after a tool result", "image part", "image marker"],
)
def test_thinking_off_opens_the_answer(messages):
    native = _render(NATIVE, messages, reasoning_effort = "none")
    assert _render(LAUNCHED, messages, reasoning_effort = "none") == native + OPENED


@pytest.mark.parametrize(
    "messages", [[USER], [USER, CALL, RESULT]], ids = ["first", "after a tool result"]
)
def test_a_request_with_tools_renders_as_before(messages):
    kwargs = {"tools": TOOLS, "reasoning_effort": "none"}
    assert _render(LAUNCHED, messages, **kwargs) == _render(NATIVE, messages, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"reasoning_effort": "low"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "none", "add_generation_prompt": False},
    ],
)
def test_thinking_on_and_a_continued_reply_render_as_before(kwargs):
    assert _render(LAUNCHED, [USER], **kwargs) == _render(NATIVE, [USER], **kwargs)


def test_the_next_turn_extends_the_opened_prompt():
    """The reply is stored under the header that opened it, so the prompt cache keeps the first turn."""
    first = _render(LAUNCHED, [USER], reasoning_effort = "none")
    turns = [USER, {"role": "assistant", "content": "Hello"}, USER]
    assert _render(LAUNCHED, turns, reasoning_effort = "none").startswith(
        first + "Hello<|end_message|>"
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"enable_thinking": False},
        {"reasoning_effort": "none"},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ],
)
def test_an_api_client_that_turns_thinking_off_gets_the_same(fields):
    from models.inference import ChatCompletionRequest
    from routes import inference as routes

    payload = ChatCompletionRequest(messages = [USER], **fields)
    routes._normalize_chat_reasoning_controls(payload)
    kwargs = routes._reasoning_template_kwargs(
        _backend(), payload.enable_thinking, payload.reasoning_effort, None
    )
    assert _render(LAUNCHED, [USER], **kwargs).endswith(OPENED)


def test_the_anthropic_route_gets_the_same():
    from models.inference import AnthropicMessagesRequest
    from routes import inference as routes

    payload = AnthropicMessagesRequest(
        model = "m", max_tokens = 8, messages = [USER], thinking = {"type": "disabled"}
    )
    args = routes._anthropic_reasoning_args(payload)
    kwargs = routes._anthropic_count_template_kwargs(_backend(), args)
    assert _render(LAUNCHED, [USER], **kwargs).endswith(OPENED)


def test_a_users_own_template_is_never_touched():
    own = NATIVE + "\n{# mine #}"
    assert _backend(override = own)._effective_chat_template(own) == own


@pytest.mark.parametrize("model_id", sorted(set(FAMILIES) - {"unsloth/Inkling-2-Mini"}))
def test_other_models_keep_their_template(model_id):
    assert open_inkling_answer_without_thinking(FAMILIES[model_id].get("chat_template")) is None


def test_a_template_with_another_generation_prefix_is_left_alone():
    assert open_inkling_answer_without_thinking(LAUNCHED) is None
    assert open_inkling_answer_without_thinking(None) is None


def test_the_thinking_switch_is_detected_as_before():
    model = "unsloth/Inkling-2-Mini-GGUF"
    assert llama_cpp.detect_reasoning_flags(LAUNCHED, model) == llama_cpp.detect_reasoning_flags(
        NATIVE, model
    )
