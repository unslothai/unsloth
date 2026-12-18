# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Hermes-3 exports a ChatML Modelfile and Tulu-3 is not given the Llama-3.1 one."""

import ast
import importlib.util
import os

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SAVE = os.path.join(_ROOT, "unsloth", "save.py")


def _load(*parts):
    """stdlib-only modules, so they load without save.py's GPU import chain."""
    path = os.path.join(_ROOT, *parts)
    spec = importlib.util.spec_from_file_location("_m_" + parts[-1][:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAPPERS = _load("unsloth", "ollama_template_mappers.py")
STUDIO = _load("studio", "backend", "utils", "datasets", "model_mappings.py")

HERMES3 = [
    "unsloth/Hermes-3-Llama-3.1-8B-bnb-4bit",
    "unsloth/Hermes-3-Llama-3.1-8B",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "unsloth/Hermes-3-Llama-3.1-70B-bnb-4bit",
    "unsloth/Hermes-3-Llama-3.1-70B",
    "NousResearch/Hermes-3-Llama-3.1-70B",
    "unsloth/Hermes-3-Llama-3.1-405B-bnb-4bit",
    "NousResearch/Hermes-3-Llama-3.1-405B",
]
TULU3 = [
    "unsloth/Llama-3.1-Tulu-3-8B-bnb-4bit",
    "unsloth/Llama-3.1-Tulu-3-8B",
    "allenai/Llama-3.1-Tulu-3-8B",
    "unsloth/Llama-3.1-Tulu-3-70B-bnb-4bit",
    "unsloth/Llama-3.1-Tulu-3-70B",
    "allenai/Llama-3.1-Tulu-3-70B",
]


def _create_ollama_modelfile():
    with open(_SAVE, encoding = "utf-8") as f:
        source = f.read()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "create_ollama_modelfile"
    )
    namespace = {
        "OLLAMA_TEMPLATES": MAPPERS.OLLAMA_TEMPLATES,
        "MODEL_TO_OLLAMA_TEMPLATE_MAPPER": MAPPERS.MODEL_TO_OLLAMA_TEMPLATE_MAPPER,
    }
    exec(compile(ast.get_source_segment(source, node), _SAVE, "exec"), namespace)
    return namespace["create_ollama_modelfile"]


class _Tokenizer:
    def __init__(
        self,
        eos_token,
        ollama_modelfile = None,
    ):
        self.eos_token = eos_token
        self._ollama_modelfile = ollama_modelfile


@pytest.mark.parametrize("name", HERMES3)
def test_hermes3_modelfile_is_chatml_with_tools(name):
    # A freshly loaded checkpoint (as Studio export does) carries no chosen Ollama template.
    for model in (name, name.lower()):
        modelfile = _create_ollama_modelfile()(_Tokenizer("<|im_end|>"), model, "./m.gguf")
        assert modelfile.startswith("\nFROM ./m.gguf\n")
        assert "<|im_start|>user\n{{ .Content }}<|im_end|>" in modelfile
        assert "<tools>" in modelfile and "<tool_call>" in modelfile
        assert "<|start_header_id|>" not in modelfile and "<|eot_id|>" not in modelfile
        assert 'PARAMETER stop "<|im_end|>"' in modelfile
        assert "temperature" not in modelfile


@pytest.mark.parametrize("name", TULU3)
def test_tulu3_skips_instead_of_writing_llama31(name):
    create = _create_ollama_modelfile()
    for model in (name, name.lower()):
        assert MAPPERS.MODEL_TO_OLLAMA_TEMPLATE_MAPPER.get(model) is None
        assert create(_Tokenizer("<|end_of_text|>"), model, "./m.gguf") is None
        # A template picked in-session with get_chat_template still wins.
        chosen = MAPPERS.OLLAMA_TEMPLATES["llama-3.1"]
        assert "<|start_header_id|>" in create(_Tokenizer("<|eot_id|>", chosen), model, ".")


def test_studio_trains_with_the_template_the_modelfile_uses():
    # Studio fine-tunes with its own mapping and exports with the Ollama one; they must agree.
    for name in HERMES3:
        assert STUDIO.MODEL_TO_TEMPLATE_MAPPER[name.lower()] == "hermes-3"
    for name in TULU3:
        assert name.lower() not in STUDIO.MODEL_TO_TEMPLATE_MAPPER


def test_llama31_instruct_keeps_its_template():
    assert (
        MAPPERS.MODEL_TO_OLLAMA_TEMPLATE_MAPPER["meta-llama/Llama-3.1-8B-Instruct"] == "llama-3.1"
    )


def test_hermes3_keeps_system_prompt_and_text_beside_tools():
    body = MAPPERS.OLLAMA_TEMPLATES["hermes-3"]
    # The system prompt is its own turn, rendered whether or not tools are present.
    assert "</tool_call><|im_end|>\n{{ end }}\n{{- if .System }}<|im_start|>system\n" in body
    assert "else if .System" not in body
    # Assistant text and tool calls are rendered together, not one instead of the other.
    assert "{{ .Content }}\n{{- if .ToolCalls }}" in body
    assert "else if .ToolCalls" not in body


def _hermes3_chat_template():
    with open(os.path.join(_ROOT, "unsloth", "chat_templates.py"), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) == "hermes3_template"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("hermes3_template not found in chat_templates.py")


def test_hermes3_training_template_keeps_tool_calls():
    sandbox = pytest.importorskip("jinja2.sandbox")

    template = sandbox.ImmutableSandboxedEnvironment().from_string(_hermes3_chat_template())
    call = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    conversation = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "w"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "20C"},
        {"role": "assistant", "content": "It is 20C."},
    ]
    turns = (
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nw<|im_end|>\n"
        '<|im_start|>assistant\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
        "</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n20C\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nIt is 20C.<|im_end|>\n"
    )
    assert template.render(messages = conversation) == turns
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
    with_tools = template.render(messages = conversation, tools = tools)
    assert with_tools.endswith(turns)
    assert (
        '<tools>\n{"type": "function", "function": {"name": "get_weather", "parameters": {}}}  </tools>'
        in with_tools
    )


def test_hermes3_parallel_tool_calls_each_get_their_own_tags():
    sandbox = pytest.importorskip("jinja2.sandbox")
    template = sandbox.ImmutableSandboxedEnvironment().from_string(_hermes3_chat_template())
    calls = [
        {"type": "function", "function": {"name": "a", "arguments": {"x": 1}}},
        {"type": "function", "function": {"name": "b", "arguments": '{"y": 2}'}},
    ]
    text = template.render(
        messages = [{"role": "assistant", "content": "On it.", "tool_calls": calls}]
    )
    assert text == (
        '<|im_start|>assistant\nOn it.\n<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "b", "arguments": {"y": 2}}\n</tool_call><|im_end|>\n'
    )
    ollama = MAPPERS.OLLAMA_TEMPLATES["hermes-3"]
    assert "{{ range $j, $call := .ToolCalls }}{{ if $j }}\n{{ end }}<tool_call>\n" in ollama
