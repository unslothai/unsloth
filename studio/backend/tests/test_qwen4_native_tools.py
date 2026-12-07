# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Qwen4 tools through Studio's real decoder, parser, and agentic loop."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))

from .test_native_reasoning_controls import (
    Qwen4Tokenizer as _ReasoningTokenizer,
    Qwen4VLProcessor,
    TokenizerWrapper,
    zoo_tokenizer_wrapper,
)

# The assistant branch of the released Inkling 2 template, trimmed to what replay detection reads.
INKLING_TEMPLATE = (
    "{%- for message in messages -%}"
    '{%- if message.role == "assistant" and message.reasoning_content -%}'
    '{{- "<|message_model|><|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}'
    "{%- endif -%}"
    '{{- "<|message_user|><|content_text|>" ~ message.content ~ "<|end_message|>" -}}'
    "{%- endfor -%}"
)


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up a weather forecast.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "postal_code": {"type": "string"},
                "days": {"type": "integer"},
                "enabled": {"type": "boolean"},
                "options": {"type": "object"},
                "stations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["city", "postal_code"],
        },
    },
}
ARGUMENTS = {
    "city": "Paris",
    "postal_code": "75001",
    "days": 2,
    "enabled": False,
    "options": {"units": "celsius"},
    "stations": ["north", "south"],
}
NATIVE_TOOLS = {"supports_tools": True, "replays_reasoning_content": True}


def _native_model_info():
    return {
        "chat_template_info": {
            "template": None,
            "native_tool_capabilities": dict(NATIVE_TOOLS),
        },
    }


def _xml_call(name, arguments):
    parameters = "".join(
        f"<parameter={key}>\n"
        f"{value if isinstance(value, str) else json.dumps(value)}\n"
        "</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


# The native contract inserts schemas in <tools>, reads reasoning_content separately,
# and replays calls/results using this XML and ChatML structure. No model code is loaded.
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/qwen4_detector.py
class Qwen4Tokenizer(_ReasoningTokenizer):
    __module__ = _ReasoningTokenizer.__module__

    def __init__(self):
        self.tools_seen = []

    def apply_chat_template(
        self,
        conversation,
        tools = None,
        add_generation_prompt = True,
        tokenize = False,
        enable_thinking = None,
        reasoning_effort = None,
        preserve_thinking = True,
        **kwargs,
    ):
        self.tools_seen.append(copy.deepcopy(tools))
        prompt = ""
        if tools:
            prompt += "<|im_start|>system\n<tools>\n"
            prompt += "\n".join(json.dumps(tool) for tool in tools)
            prompt += "\n</tools><|im_end|>\n"
        for message in conversation:
            role = message["role"]
            prompt += f"<|im_start|>{role}\n"
            if role == "assistant":
                prompt += f"<think>{message.get('reasoning_content') or ''}</think>"
            prompt += message.get("content") or ""
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                prompt += _xml_call(function["name"], arguments)
            if role == "tool":
                prompt += "\n"
            prompt += "<|im_end|>\n"
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n<think>"
        return prompt


Qwen4Tokenizer.apply_chat_template.__module__ = Qwen4Tokenizer.__module__


@pytest.fixture(params = ["native", "mlx", "mlx_zoo", "processor", "processor_mlx_zoo"])
def native_renderer(request):
    tokenizer = Qwen4Tokenizer()
    if request.param == "mlx":
        return TokenizerWrapper(tokenizer)
    if request.param in ("mlx_zoo", "processor_mlx_zoo"):
        tokenizer = zoo_tokenizer_wrapper(tokenizer)
    if request.param in ("processor", "processor_mlx_zoo"):
        return Qwen4VLProcessor(tokenizer)
    return tokenizer


def test_verified_native_renderer_advertises_tools_and_separate_reasoning(native_renderer):
    from core.inference.chat_template_helpers import native_tool_capabilities
    assert native_tool_capabilities(native_renderer) == NATIVE_TOOLS


@pytest.mark.parametrize("wrapper", [TokenizerWrapper, zoo_tokenizer_wrapper])
def test_active_callable_override_cannot_inherit_native_tools(wrapper):
    from core.inference.chat_template_helpers import native_tool_capabilities
    tokenizer = wrapper(Qwen4Tokenizer(), chat_template = lambda *args, **kwargs: "plain")
    assert native_tool_capabilities(tokenizer) == {}


@pytest.mark.parametrize("template", ["plain", "{{ messages }}", {"default": "{{ messages }}"}])
def test_template_replacement_cannot_inherit_native_tools(template):
    from core.inference.chat_template_helpers import native_tool_capabilities

    tokenizer = Qwen4Tokenizer()
    tokenizer.chat_template = template
    assert native_tool_capabilities(zoo_tokenizer_wrapper(tokenizer)) == {}


@pytest.mark.parametrize(
    "render",
    [
        lambda self,
        conversation,
        enable_thinking = None,
        reasoning_effort = None,
        preserve_thinking = True,
        **kwargs: "plain",
        lambda self,
        conversation,
        tools = None,
        reasoning_effort = None,
        preserve_thinking = True,
        **kwargs: "plain",
        lambda self,
        conversation,
        tools = None,
        enable_thinking = None,
        preserve_thinking = True,
        **kwargs: "plain",
        lambda self,
        conversation,
        tools = None,
        enable_thinking = None,
        reasoning_effort = None,
        **kwargs: "plain",
        lambda self, conversation, **kwargs: "plain",
    ],
    ids = ["missing-tools", "missing-enable", "missing-effort", "missing-preserve", "kwargs-only"],
)
def test_native_identity_requires_all_explicit_control_parameters(render):
    from core.inference.chat_template_helpers import native_tool_capabilities

    render.__module__ = Qwen4Tokenizer.__module__
    render.__qualname__ = "Qwen4Tokenizer.apply_chat_template"
    tokenizer_class = type(
        "Qwen4Tokenizer",
        (),
        {
            "__module__": Qwen4Tokenizer.__module__,
            "chat_template": None,
            "apply_chat_template": render,
        },
    )
    assert native_tool_capabilities(tokenizer_class()) == {}


def test_unknown_wrapper_does_not_advertise_its_nested_tokenizer_tools():
    from core.inference.chat_template_helpers import native_tool_capabilities
    tokenizer = SimpleNamespace(
        chat_template = None,
        _tokenizer = Qwen4Tokenizer(),
        apply_chat_template = lambda conversation, **kwargs: "plain",
    )
    assert native_tool_capabilities(tokenizer) == {}


def test_worker_native_metadata_selects_separate_reasoning_replay():
    from core.inference.chat_template_helpers import replays_reasoning_content
    assert replays_reasoning_content(None, _native_model_info()) is True


@pytest.mark.parametrize("template", ["", "plain", "{{ messages }}", {"default": "{{ messages }}"}])
def test_explicit_template_wins_over_native_replay_metadata(template):
    from core.inference.chat_template_helpers import replays_reasoning_content
    assert replays_reasoning_content(None, _native_model_info(), template = template) is False


@pytest.mark.parametrize("template", ["", "plain", "{{ messages }}"])
def test_effective_worker_template_wins_over_native_replay_metadata(template):
    from core.inference.chat_template_helpers import replays_reasoning_content

    info = _native_model_info()
    info["chat_template_info"]["template"] = template
    assert replays_reasoning_content(None, info) is False


def test_shipped_template_keeps_controlling_replay_beside_an_accepted_override():
    # A tool turn whose schemas the override drops renders through the shipped template.
    from core.inference.chat_template_helpers import replays_reasoning_content
    info = {
        "chat_template_info": {"template": INKLING_TEMPLATE},
        "chat_template_override_requested": "{{ messages }}",
        "chat_template_override_reason": None,
    }
    assert replays_reasoning_content(None, info) is True


def test_live_native_renderer_wins_over_stale_unsupported_metadata(native_renderer):
    from core.inference.chat_template_helpers import replays_reasoning_content
    info = {"chat_template_info": {"template": None, "native_tool_capabilities": {}}}
    assert replays_reasoning_content(native_renderer, info) is True


@pytest.mark.parametrize("active_override", [False, True])
def test_live_non_native_renderer_wins_over_stale_native_metadata(active_override):
    from core.inference.chat_template_helpers import replays_reasoning_content
    if active_override:
        tokenizer = zoo_tokenizer_wrapper(Qwen4Tokenizer(), chat_template = lambda *a, **kw: "plain")
    else:
        tokenizer = SimpleNamespace(
            chat_template = None, apply_chat_template = lambda *a, **kw: "plain"
        )
    assert replays_reasoning_content(tokenizer, _native_model_info()) is False


class _OutputTokenizer:
    """Qwen4's boundary tokens are special; the XML body is ordinary text."""

    def __init__(self):
        self.pieces = {
            1: "<think>",
            2: "Look up the weather.",
            3: "</think>",
            4: "<tool_call>",
            5: _xml_call("get_weather", ARGUMENTS)[len("<tool_call>") : -len("</tool_call>")],
            6: "</tool_call>",
            7: "<|im_end|>",
        }
        self.all_special_ids = [1, 3, 4, 6, 7]

    def convert_ids_to_tokens(self, token_id):
        return self.pieces[token_id]

    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens = False,
        **kwargs,
    ):
        return "".join(
            self.pieces[token_id]
            for token_id in token_ids
            if not skip_special_tokens or token_id not in self.all_special_ids
        )


def test_native_boundary_decoder_keeps_tool_and_thinking_tokens_but_drops_eos():
    from core.inference.native_tool_tokens import NativeToolTokenDecoder

    decoder = NativeToolTokenDecoder(_OutputTokenizer())
    decoded = decoder.decode(range(1, 8))
    assert decoded == "<think>Look up the weather.</think>" + _xml_call("get_weather", ARGUMENTS)
    assert decoder.preserves("<tool_call>")
    assert decoder.preserves("</tool_call>")
    assert "<|im_end|>" not in decoded


@pytest.mark.parametrize("heal", [False, True])
def test_native_tool_round_trip_replays_results_and_separate_reasoning(heal):
    from core.inference.chat_template_helpers import (
        apply_chat_template_for_generation,
        renderable_tool_catalog,
        replays_reasoning_content,
    )
    from core.inference.native_tool_tokens import NativeToolTokenDecoder
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    tokenizer = Qwen4Tokenizer()
    renderer = zoo_tokenizer_wrapper(tokenizer)
    model_info = _native_model_info()
    decoder = NativeToolTokenDecoder(_OutputTokenizer())
    conversations, prompts, executed = [], [], []

    def single_turn(conversation, *, active_tools = None):
        conversations.append(copy.deepcopy(conversation))
        prompts.append(
            apply_chat_template_for_generation(renderer, conversation, tools = active_tools)
        )
        if len(conversations) == 1:
            for end in range(1, 8):
                yield decoder.decode(range(1, end + 1))
        else:
            yield "Paris is sunny."

    def execute_tool(name, arguments, **kwargs):
        executed.append((name, arguments))
        return "Paris: sunny, 22 C"

    events = list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "What is the weather?"}],
            tools = [TOOL],
            execute_tool = execute_tool,
            max_tool_iterations = 2,
            auto_heal_tool_calls = heal,
            nudge_tool_calls = False,
            permission_mode = "off",
            split_reasoning_content = replays_reasoning_content(None, model_info),
            renderable_tools = renderable_tool_catalog([TOOL], None, model_info),
        )
    )

    assert executed == [("get_weather", ARGUMENTS)]
    assert tokenizer.tools_seen[0] == [TOOL]
    assert json.dumps(TOOL) in prompts[0]
    assert len(conversations) == 2
    assistant, result = conversations[1][-2:]
    assert assistant["role"] == "assistant"
    assert assistant["reasoning_content"] == "Look up the weather."
    assert assistant["content"] == ""
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == ARGUMENTS
    assert result["role"] == "tool"
    assert result["tool_call_id"] == assistant["tool_calls"][0]["id"]
    assert result["content"] == "Paris: sunny, 22 C"
    assert "<think>Look up the weather.</think><tool_call>" in prompts[1]
    assert "<think></think><think>" not in prompts[1]
    assert "<|im_start|>tool\nParis: sunny, 22 C\n<|im_end|>" in prompts[1]
    assert len([event for event in events if event["type"] == "tool_start"]) == 1
    assert len([event for event in events if event["type"] == "tool_end"]) == 1
    content = [event["text"] for event in events if event["type"] == "content"]
    assert content[-1] == "Paris is sunny."
    assert all("<tool_call>" not in text for text in content)
