# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path

import pytest

from core.inference.llama_cpp import detect_reasoning_flags

_TEMPLATES = Path(__file__).resolve().parents[1] / "assets" / "chat_templates"

# Reduced from Qwen3.8's template: the effort sentence opens the system block, medium adds none.
_EFFORT_AT_START = (
    "{%- if enable_thinking is defined and not enable_thinking %}{%- set note = '' %}"
    "{%- elif reasoning_effort == 'high' %}{%- set note = 'Think hard.' %}"
    "{%- elif reasoning_effort == 'low' %}{%- set note = 'Think briefly.' %}"
    "{%- else %}{%- set note = '' %}{%- endif %}"
    "<|im_start|>system\n{{ note }}{{ messages[0].content }}<|im_end|>\n"
    "{%- for m in messages[1:] %}<|im_start|>{{ m.role }}\n"
    "{%- if m.role == 'assistant' %}{% generation %}{{ m.content }}{% endgeneration %}"
    "{%- else %}{{ m.content }}{%- endif %}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
    "{# reasoning_effort in ['low', 'medium', 'high'] #}"
)

# Qwen3 style: the switch only touches the generation prompt at the end.
_EFFORT_AT_END = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and not enable_thinking %}<think></think>{%- endif %}{%- endif %}"
)


def test_effort_in_the_system_block_splits_groups():
    flags = detect_reasoning_flags(_EFFORT_AT_START, "unsloth/Qwen3.8-27B-GGUF", log_level = "debug")
    assert flags["reasoning_style"] == "enable_thinking_effort"
    groups = flags["reasoning_prefix_groups"]
    assert groups["off"] == groups["medium"]
    assert len({groups["off"], groups["low"], groups["high"]}) == 3


def test_switch_at_the_end_reports_no_groups():
    flags = detect_reasoning_flags(_EFFORT_AT_END, "unsloth/Qwen3-8B-GGUF", log_level = "debug")
    assert flags["supports_reasoning"]
    assert flags["reasoning_prefix_groups"] is None


def test_unrenderable_template_reports_no_groups():
    broken = _EFFORT_AT_START.replace(
        "{%- endif %}<|im_start|>system", "{%- endif %}{{ raise_exception('x') }}"
    )
    flags = detect_reasoning_flags(broken, "x", log_level = "debug")
    assert flags["reasoning_prefix_groups"] is None


# Gemma 4 style: a plain on/off switch that writes a marker into the system block.
_TOGGLE_AT_START = (
    "<|turn>system\n{%- if enable_thinking %}<|think|>\n{%- endif %}{{ messages[0].content }}<turn|>\n"
    "{%- for m in messages[1:] %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|turn>model\n{%- endif %}"
)


def test_plain_toggle_in_the_system_block_splits_on_and_off():
    flags = detect_reasoning_flags(_TOGGLE_AT_START, "google/gemma-4", log_level = "debug")
    assert flags["reasoning_style"] == "enable_thinking"
    groups = flags["reasoning_prefix_groups"]
    assert groups["on"] != groups["off"]


_EFFORT_WITH_OFF_ALIAS = _EFFORT_AT_START.replace(
    "{%- if enable_thinking",
    "{%- if reasoning_effort not in ['off', 'low', 'medium', 'high'] %}"
    "{{ raise_exception('bad effort') }}{%- endif %}{%- if enable_thinking",
    1,
).replace("['low', 'medium', 'high'] #}", "['off', 'low', 'medium', 'high'] #}")


def test_validated_off_alias_still_reports_groups():
    flags = detect_reasoning_flags(
        _EFFORT_WITH_OFF_ALIAS, "unsloth/GLM-5.2-GGUF", log_level = "debug"
    )
    groups = flags["reasoning_prefix_groups"]
    assert groups is not None
    assert groups["off"] == groups["medium"] != groups["high"]


def test_only_mlx_safetensors_loads_report_groups():
    from routes.inference import _sf_reasoning_prefix_groups

    flags = {"reasoning_prefix_groups": {"off": 0, "on": 1}}
    assert _sf_reasoning_prefix_groups(flags, {"is_mlx": True}) == {"off": 0, "on": 1}
    assert _sf_reasoning_prefix_groups(flags, {"is_mlx": False}) is None
    assert _sf_reasoning_prefix_groups(flags, {}) is None


_TOGGLE_ONLY_WITHOUT_SYSTEM = (
    "{%- if messages[0].role == 'system' %}<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n"
    "{%- set rest = messages[1:] %}{%- else %}<|im_start|>system\n"
    "{%- if enable_thinking is defined and enable_thinking %}<|think|>{%- endif %}<|im_end|>\n"
    "{%- set rest = messages %}{%- endif %}"
    "{%- for m in rest %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
)


def test_a_switch_written_only_without_a_system_turn_still_splits():
    flags = detect_reasoning_flags(
        _TOGGLE_ONLY_WITHOUT_SYSTEM, "unsloth/gemma-4-E2B-it-GGUF", log_level = "debug"
    )
    assert flags["reasoning_style"] == "enable_thinking"
    groups = flags["reasoning_prefix_groups"]
    assert groups is not None and groups["on"] != groups["off"]


def test_runtime_tojson_arguments_and_special_tokens_render():
    template = "{{ bos_token }}" + _TOGGLE_AT_START.replace(
        "{{ messages[0].content }}", "{{ messages[0].content | tojson(ensure_ascii = False) }}", 1
    )
    assert "tojson(ensure_ascii" in template
    flags = detect_reasoning_flags(template, "unsloth/gemma-4-E2B-it-GGUF", log_level = "debug")
    groups = flags["reasoning_prefix_groups"]
    assert groups is not None and groups["on"] != groups["off"]


# Qwen3.6 / Qwen3.8 style: past thoughts are replayed only with Preserve thinking.
_PRESERVE_GATE = (
    "{%- if m.role == 'assistant' and m.reasoning_content and preserve_thinking %}"
    "<think>{{ m.reasoning_content }}</think>{%- endif %}"
)


def test_preserve_thinking_that_rewrites_past_turns_splits_its_own_groups():
    at_end = _EFFORT_AT_END.replace("\n{{ m.content }}", "\n" + _PRESERVE_GATE + "{{ m.content }}")
    flags = detect_reasoning_flags(at_end, "unsloth/Qwen3.6-27B-GGUF", log_level = "debug")
    groups = flags["reasoning_prefix_groups"]
    assert groups["off"] == groups["on"]
    assert groups["preserve_off"] != groups["preserve_on"]
    assert groups["preserve_tools_off"] != groups["preserve_tools_on"]


@pytest.mark.parametrize("name", ["gemma-4", "gemma-4-edge"])
def test_gemma_4_preserves_only_tool_call_thoughts(name):
    template = (_TEMPLATES / f"{name}.jinja").read_text(encoding = "utf-8")
    flags = detect_reasoning_flags(template, "unsloth/gemma-4-E2B-it-GGUF", log_level = "debug")
    groups = flags["reasoning_prefix_groups"]
    assert groups["preserve_tools_off"] != groups["preserve_tools_on"]
    assert "preserve_on" not in groups


def test_preserve_thinking_that_changes_nothing_adds_no_groups():
    unused = "{%- set keep = preserve_thinking | default(false) %}"
    flags = detect_reasoning_flags(
        unused + _TOGGLE_AT_START, "unsloth/gemma-4-E2B-it-GGUF", log_level = "debug"
    )
    assert flags["supports_preserve_thinking"]
    assert flags["reasoning_prefix_groups"] == {"off": 0, "on": 1}
