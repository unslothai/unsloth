# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tools through a Python chat renderer with no template text (Qwen4 on MLX)."""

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


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up a weather forecast.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "options": {"type": "object"},
            },
            "required": ["city"],
        },
    },
}
ARGUMENTS = {"city": "Paris", "days": 2, "options": {"units": "celsius"}}
RENDERER_TOOLS = {"supports_tools": True, "replays_reasoning_content": True}


def _xml_call(name, arguments):
    parameters = "".join(
        f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value)}\n</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


# Mirrors encoding_qwen4.py's text render: schemas in <tools>, thoughts read from
# reasoning_content (content always gets its own think block), calls as XML.
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py
class Qwen4LikeRenderer:
    chat_template = None

    def __init__(
        self,
        call_xml = True,
        schemas = True,
        results = True,
        reasoning = True,
    ):
        self.call_xml = call_xml
        self.reasoning = reasoning
        self.schemas = schemas
        self.results = results
        self.tools_seen = []

    def apply_chat_template(
        self,
        conversation,
        tools = None,
        add_generation_prompt = True,
        tokenize = False,
        **kwargs,
    ):
        self.tools_seen.append(copy.deepcopy(tools))
        prompt = ""
        if tools and self.schemas:
            prompt += "<|im_start|>system\n<tools>\n"
            prompt += "\n".join(json.dumps(tool) for tool in tools)
            prompt += "\n</tools><|im_end|>\n"
        for message in conversation:
            role = message["role"]
            prompt += f"<|im_start|>{role}\n"
            if role == "assistant":
                prompt += (
                    f"<think>{(self.reasoning and message.get('reasoning_content')) or ''}</think>"
                )
            if role != "tool" or self.results:
                prompt += message.get("content") or ""
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if self.call_xml:
                    prompt += _xml_call(function["name"], arguments)
                else:
                    prompt += f"<tool_call>{json.dumps({'name': function['name'], 'arguments': arguments})}</tool_call>"
            if role == "tool":
                prompt += "\n"
            prompt += "<|im_end|>\n"
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n<think>"
        return prompt


class _ForwardingWrapper:
    """mlx-lm's TokenizerWrapper forwards **kwargs to the wrapped tokenizer."""

    chat_template = None

    def __init__(self, inner):
        self._tokenizer = inner

    def apply_chat_template(self, *args, **kwargs):
        return self._tokenizer.apply_chat_template(*args, **kwargs)


@pytest.mark.parametrize("wrap", [False, True])
def test_probe_reads_xml_tools_and_field_replay(wrap):
    from core.inference.chat_template_helpers import renderer_tool_flags
    renderer = Qwen4LikeRenderer()
    assert renderer_tool_flags(_ForwardingWrapper(renderer) if wrap else renderer) == RENDERER_TOOLS


def _ignores_tools(conversation, **kwargs):
    return "".join(m.get("content") or "" for m in conversation)


def _raises(*args, **kwargs):
    raise TypeError("no tools")


@pytest.mark.parametrize(
    "renderer",
    [
        Qwen4LikeRenderer(call_xml = False),
        Qwen4LikeRenderer(schemas = False),
        Qwen4LikeRenderer(results = False),
        SimpleNamespace(chat_template = None, apply_chat_template = _ignores_tools),
        SimpleNamespace(chat_template = None, apply_chat_template = _raises),
    ],
    ids = ["json-calls", "no-schemas", "no-results", "ignores-tools", "raises"],
)
def test_probe_offers_no_tools_the_loop_cannot_parse(renderer):
    from core.inference.chat_template_helpers import renderer_tool_flags
    assert renderer_tool_flags(renderer) is None


def test_probe_rejects_non_text_output_and_reads_a_renderer_without_field_replay():
    from core.inference.chat_template_helpers import renderer_tool_flags

    silent = SimpleNamespace(chat_template = None, apply_chat_template = lambda *a, **k: None)
    assert renderer_tool_flags(silent) is None
    assert renderer_tool_flags(Qwen4LikeRenderer(reasoning = False)) == {
        "supports_tools": True,
        "replays_reasoning_content": False,
    }


def test_mlx_capture_records_renderer_tools():
    from core.inference import mlx_inference

    backend = mlx_inference.MLXInferenceBackend.__new__(mlx_inference.MLXInferenceBackend)
    backend.models = {
        "py": {"tokenizer": Qwen4LikeRenderer(), "processor": None},
        "jinja": {"tokenizer": SimpleNamespace(chat_template = "{{ tools }}"), "processor": None},
    }
    backend._populate_chat_template_info("py", None)
    backend._populate_chat_template_info("jinja")
    assert backend.models["py"]["chat_template_info"]["renderer_tools"] == RENDERER_TOOLS
    assert backend.models["jinja"]["chat_template_info"]["renderer_tools"] is None


def test_mlx_capture_keeps_flags_probed_before_an_override_was_installed():
    """An override on a template-less tokenizer must not be read as the model's own renderer."""
    from core.inference import mlx_inference

    backend = mlx_inference.MLXInferenceBackend.__new__(mlx_inference.MLXInferenceBackend)
    overridden = Qwen4LikeRenderer()
    overridden.chat_template = "{{ messages }}"
    backend.models = {"m": {"tokenizer": overridden, "processor": None}}
    probed = mlx_inference._python_renderer_flags(SimpleNamespace(chat_template = None))
    backend._populate_chat_template_info("m", None, probed)

    info = backend.models["m"]["chat_template_info"]
    assert (info["renderer_tools"], info["renderer_reasoning"]) == (None, None)


def _backend(
    template = None,
    renderer_tools = RENDERER_TOOLS,
    renderer_reasoning = None,
):
    info = {"template": template, "has_template": template is not None}
    info["renderer_tools"] = renderer_tools
    info["renderer_reasoning"] = renderer_reasoning
    return SimpleNamespace(
        active_model_name = "m", models = {"m": {"is_vision": False, "chat_template_info": info}}
    )


def test_route_advertises_tools_of_a_python_renderer():
    from routes.inference import _detect_safetensors_features, _sf_rendered_features

    backend = _backend()
    assert _sf_rendered_features(backend, backend.models["m"])[0]["supports_tools"] is True
    assert (
        _detect_safetensors_features(_backend(renderer_tools = None), None)["supports_tools"] is False
    )
    # Qwen4 records both; the reasoning flags must not clear tool support.
    reasoning = {
        "supports_reasoning": True,
        "reasoning_style": "enable_thinking",
        "supports_tools": False,
    }
    both = _detect_safetensors_features(_backend(renderer_reasoning = reasoning), None)
    assert (both["supports_reasoning"], both["supports_tools"]) == (True, True)


def test_route_prefers_template_text_over_renderer_tools():
    from routes.inference import _detect_safetensors_features
    assert _detect_safetensors_features(_backend(), "{{ messages }}")["supports_tools"] is False


def test_replay_follows_renderer_metadata_only_without_template_text():
    from core.inference.chat_template_helpers import replays_reasoning_content

    info = _backend().models["m"]
    assert replays_reasoning_content(None, info) is True
    assert replays_reasoning_content(Qwen4LikeRenderer(), info) is True
    assert replays_reasoning_content(None, info, template = "{{ messages }}") is False
    assert replays_reasoning_content(None, _backend(template = "{{ messages }}").models["m"]) is False
    assert replays_reasoning_content(None, _backend(renderer_tools = None).models["m"]) is False
    no_field = {"supports_tools": True, "replays_reasoning_content": False}
    assert replays_reasoning_content(None, _backend(renderer_tools = no_field).models["m"]) is False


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


@pytest.mark.parametrize("heal", [False, True])
def test_tool_round_trip_replays_result_and_separate_reasoning(heal):
    from core.inference.chat_template_helpers import (
        apply_chat_template_for_generation,
        renderable_tool_catalog,
        replays_reasoning_content,
    )
    from core.inference.native_tool_tokens import NativeToolTokenDecoder
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    renderer = Qwen4LikeRenderer()
    model_info = _backend().models["m"]
    decoder = NativeToolTokenDecoder(_OutputTokenizer())
    conversations, prompts, executed = [], [], []

    def single_turn(conversation, *, active_tools = None):
        conversations.append(copy.deepcopy(conversation))
        prompts.append(
            apply_chat_template_for_generation(
                _ForwardingWrapper(renderer), conversation, tools = active_tools
            )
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
    assert renderer.tools_seen[0] == [TOOL]
    assistant, result = conversations[1][-2:]
    assert assistant["reasoning_content"] == "Look up the weather."
    assert assistant["content"] == ""
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == ARGUMENTS
    assert result["tool_call_id"] == assistant["tool_calls"][0]["id"]
    assert "<think>Look up the weather.</think><tool_call>" in prompts[1]
    assert "<think></think><think>" not in prompts[1]
    assert "<|im_start|>tool\nParis: sunny, 22 C\n<|im_end|>" in prompts[1]
    content = [event["text"] for event in events if event["type"] == "content"]
    assert content[-1] == "Paris is sunny."
    assert all("<tool_call>" not in text for text in content)
