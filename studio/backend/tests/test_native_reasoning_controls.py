# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native renderer capability and disabled-thinking contracts, without model downloads."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


# The public signature and control validation are from the native Qwen4 renderer:
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenization_qwen4.py
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py
# The stand-in renders only enough of a prompt to observe Studio's control translation.
class Qwen4Tokenizer:
    __module__ = "transformers_modules.fixture.revision.tokenization_qwen4"
    chat_template = None

    def apply_chat_template(
        self,
        conversation,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: Literal["xhigh", "high", "low", "off"] | None = None,
        preserve_thinking: bool | None = True,
        **kwargs,
    ):
        if reasoning_effort not in (None, "low", "high", "xhigh", "off"):
            raise ValueError("unsupported reasoning_effort")
        if enable_thinking is False and reasoning_effort not in (None, "off"):
            raise ValueError("conflicting thinking settings")
        if enable_thinking is True and reasoning_effort == "off":
            raise ValueError("conflicting thinking settings")
        effort = "off" if enable_thinking is False else reasoning_effort or "high"
        text = "".join(str(message.get("content", "")) for message in conversation)
        if preserve_thinking is not False:
            text += "".join(message.get("reasoning_content", "") for message in conversation)
        prompt = f"effort={effort}\n{text}"
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n<think>"
            if effort == "off":
                prompt += "</think>"
        return prompt


Qwen4Tokenizer.apply_chat_template.__module__ = Qwen4Tokenizer.__module__


class TokenizerWrapper:
    __module__ = "mlx_lm.tokenizer_utils"

    def __init__(
        self,
        tokenizer,
        chat_template = None,
    ):
        self._tokenizer = tokenizer
        self._chat_template = chat_template

    @property
    def chat_template(self):
        return self._tokenizer.chat_template

    def apply_chat_template(
        self,
        *args,
        tokenize = True,
        **kwargs,
    ):
        # mlx-lm supplies its inferred thinking default before invoking the renderer.
        kwargs.setdefault("enable_thinking", True)
        if self._chat_template is not None:
            return self._chat_template(*args, **kwargs)
        return self._tokenizer.apply_chat_template(*args, tokenize = tokenize, **kwargs)


TokenizerWrapper.apply_chat_template.__module__ = TokenizerWrapper.__module__


def zoo_tokenizer_wrapper(tokenizer, chat_template = None):
    # FastMLXModel patches TokenizerWrapper in place, without functools.wraps:
    # https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/mlx/loader.py
    # Keep its real method identity and both delegation branches in this stand-in.
    def tokenizer_wrapper_apply_chat_template(
        self,
        *args,
        tokenize = True,
        **kwargs,
    ):
        if tokenize and kwargs.get("return_dict") and self._chat_template is None:
            kwargs.setdefault("enable_thinking", True)
            return self._tokenizer.apply_chat_template(*args, tokenize = tokenize, **kwargs)
        return TokenizerWrapper.apply_chat_template(self, *args, tokenize = tokenize, **kwargs)

    tokenizer_wrapper_apply_chat_template.__module__ = "unsloth_zoo.mlx.loader"
    tokenizer_wrapper_apply_chat_template.__qualname__ = (
        "_patch_mlx_tokenizer_call.<locals>.tokenizer_wrapper_apply_chat_template"
    )
    tokenizer_wrapper_apply_chat_template._unsloth_mlx_call = True
    patched_class = type(
        "TokenizerWrapper",
        (),
        {
            "__module__": "mlx_lm.tokenizer_utils",
            "__init__": TokenizerWrapper.__init__,
            "chat_template": TokenizerWrapper.chat_template,
            "apply_chat_template": tokenizer_wrapper_apply_chat_template,
            "_unsloth_mlx_apply_chat_template": True,
        },
    )
    return patched_class(tokenizer, chat_template = chat_template)


class Qwen4VLProcessor:
    __module__ = "transformers_modules.fixture.revision.processing_qwen4"
    chat_template = None

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(
        self,
        conversation,
        tools = None,
        **kwargs,
    ):
        if self.chat_template is not None:
            raise ValueError("Qwen4VLProcessor does not use a Jinja chat_template")
        return self.tokenizer.apply_chat_template(conversation, tools = tools, **kwargs)


Qwen4VLProcessor.apply_chat_template.__module__ = Qwen4VLProcessor.__module__


@pytest.fixture(
    params = [
        "tokenizer",
        "mlx",
        "mlx_zoo",
        "processor",
        "processor_mlx",
        "processor_mlx_zoo",
    ]
)
def native_renderer(request):
    tokenizer = Qwen4Tokenizer()
    if request.param in ("mlx", "processor_mlx"):
        tokenizer = TokenizerWrapper(tokenizer)
    elif request.param in ("mlx_zoo", "processor_mlx_zoo"):
        tokenizer = zoo_tokenizer_wrapper(tokenizer)
    if request.param in ("processor", "processor_mlx", "processor_mlx_zoo"):
        return Qwen4VLProcessor(tokenizer)
    return tokenizer


def test_native_renderer_advertises_supported_controls_without_jinja(native_renderer):
    from core.inference.chat_template_helpers import native_reasoning_flags
    assert native_reasoning_flags(native_renderer) == {
        "supports_reasoning": True,
        "reasoning_style": "enable_thinking_effort",
        "reasoning_always_on": False,
        "reasoning_effort_levels": ["low", "high", "xhigh"],
        "reasoning_effort_default": "high",
        "supports_preserve_thinking": True,
        "preserve_thinking_default": True,
    }


@pytest.mark.parametrize(
    "template",
    [
        "{{ messages }}",
        {"default": "{{ messages }}"},
        [{"name": "default", "template": "{{ messages }}"}],
        ({"name": "default", "template": "{{ messages }}"},),
    ],
)
def test_native_profile_does_not_replace_string_or_named_templates(template):
    from core.inference.chat_template_helpers import native_reasoning_flags

    tokenizer = Qwen4Tokenizer()
    tokenizer.chat_template = template
    assert native_reasoning_flags(tokenizer) == {}
    assert native_reasoning_flags(TokenizerWrapper(tokenizer)) == {}
    assert native_reasoning_flags(zoo_tokenizer_wrapper(tokenizer)) == {}


@pytest.mark.parametrize("wrapper", [TokenizerWrapper, zoo_tokenizer_wrapper])
def test_active_mlx_callable_override_does_not_inherit_native_controls(wrapper):
    from core.inference.chat_template_helpers import native_reasoning_flags
    tokenizer = wrapper(Qwen4Tokenizer(), chat_template = lambda *args, **kwargs: "plain")
    assert native_reasoning_flags(tokenizer) == {}


def test_unrelated_callable_template_does_not_invent_reasoning_support():
    from core.inference.chat_template_helpers import native_reasoning_flags
    tokenizer = SimpleNamespace(
        chat_template = lambda *args, **kwargs: "plain",
        apply_chat_template = lambda *args, **kwargs: "plain",
    )
    assert native_reasoning_flags(tokenizer) == {}


def test_tokenizer_name_without_native_module_is_not_evidence():
    from core.inference.chat_template_helpers import native_reasoning_flags

    def apply_chat_template(
        self,
        conversation,
        enable_thinking = None,
        reasoning_effort = None,
        preserve_thinking = True,
        **kwargs,
    ):
        return "plain"

    apply_chat_template.__qualname__ = "Qwen4Tokenizer.apply_chat_template"
    unrelated = type(
        "Qwen4Tokenizer",
        (),
        {"chat_template": None, "apply_chat_template": apply_chat_template},
    )
    assert native_reasoning_flags(unrelated()) == {}


def test_native_module_without_explicit_controls_is_not_evidence():
    from core.inference.chat_template_helpers import native_reasoning_flags

    def apply_chat_template(self, conversation, **kwargs):
        return "plain"

    apply_chat_template.__module__ = Qwen4Tokenizer.__module__
    apply_chat_template.__qualname__ = "Qwen4Tokenizer.apply_chat_template"
    unrelated = type(
        "Qwen4Tokenizer",
        (),
        {
            "__module__": Qwen4Tokenizer.__module__,
            "chat_template": None,
            "apply_chat_template": apply_chat_template,
        },
    )
    assert native_reasoning_flags(unrelated()) == {}


@pytest.mark.parametrize("nested_name", ["tokenizer", "_tokenizer"])
def test_unknown_wrapper_does_not_inherit_nested_tokenizer_controls(nested_name):
    from core.inference.chat_template_helpers import native_reasoning_flags
    wrapper = SimpleNamespace(
        chat_template = None,
        apply_chat_template = lambda *args, **kwargs: "plain",
        **{nested_name: Qwen4Tokenizer()},
    )
    assert native_reasoning_flags(wrapper) == {}


def test_native_processor_requires_a_native_tokenizer():
    from core.inference.chat_template_helpers import native_reasoning_flags
    tokenizer = SimpleNamespace(
        chat_template = None,
        apply_chat_template = lambda *args, **kwargs: "plain",
    )
    assert native_reasoning_flags(Qwen4VLProcessor(tokenizer)) == {}


def test_native_processor_with_a_jinja_override_does_not_advertise_native_controls():
    from core.inference.chat_template_helpers import native_reasoning_flags

    processor = Qwen4VLProcessor(Qwen4Tokenizer())
    processor.chat_template = "{{ messages }}"
    assert native_reasoning_flags(processor) == {}


def test_mutating_one_profile_does_not_change_the_next_load():
    from core.inference.chat_template_helpers import native_reasoning_flags

    first = native_reasoning_flags(Qwen4Tokenizer())
    first["reasoning_effort_levels"].clear()
    assert native_reasoning_flags(Qwen4Tokenizer())["reasoning_effort_levels"] == [
        "low",
        "high",
        "xhigh",
    ]


@pytest.mark.parametrize("enable_thinking", [None, False])
def test_none_effort_renders_a_closed_thinking_prefill(native_renderer, enable_thinking):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    prompt = apply_chat_template_for_generation(
        native_renderer,
        [{"role": "user", "content": "Hello"}],
        enable_thinking = enable_thinking,
        reasoning_effort = "none",
    )
    assert prompt.startswith("effort=off\nHello")
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


def test_none_effort_turns_thinking_off_beside_an_enabled_gate(native_renderer):
    # The response parser treats "none" as Off for this style, so the render must too.
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    prompt = apply_chat_template_for_generation(
        native_renderer,
        [{"role": "user", "content": "Hello"}],
        enable_thinking = True,
        reasoning_effort = "none",
    )
    assert prompt.startswith("effort=off\nHello")
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


@pytest.mark.parametrize(
    "effort, rendered",
    [("minimal", "low"), ("medium", "low"), ("max", "xhigh"), ("bogus", "high")],
)
def test_api_efforts_outside_the_native_levels_are_clamped(native_renderer, effort, rendered):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation
    prompt = apply_chat_template_for_generation(
        native_renderer,
        [{"role": "user", "content": "Hello"}],
        enable_thinking = True,
        reasoning_effort = effort,
    )
    assert prompt.startswith(f"effort={rendered}\nHello")


def test_disabled_gate_beside_an_effort_renders_off(native_renderer):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    prompt = apply_chat_template_for_generation(
        native_renderer,
        [{"role": "user", "content": "Hello"}],
        enable_thinking = False,
        reasoning_effort = "high",
    )
    assert prompt.startswith("effort=off\nHello")
    assert prompt.endswith("<think></think>")


def test_mlx_rejects_a_template_override_the_native_renderer_would_ignore():
    from core.inference.mlx_inference import (
        MLX_TEMPLATE_PYTHON_RENDERER,
        _template_override_status,
    )

    targets, status = _template_override_status(
        "{{ messages }}", TokenizerWrapper(Qwen4Tokenizer()), None
    )
    assert targets == []
    assert status["reason"] == MLX_TEMPLATE_PYTHON_RENDERER


@pytest.mark.parametrize("effort", ["low", "high", "xhigh"])
def test_native_enabled_effort_still_reaches_the_renderer(native_renderer, effort):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    prompt = apply_chat_template_for_generation(
        native_renderer,
        [{"role": "user", "content": "Hello"}],
        reasoning_effort = effort,
    )
    assert prompt.startswith(f"effort={effort}\nHello")
    assert prompt.endswith("<think>")


def test_none_translation_preserves_explicit_history_controls(native_renderer):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    prompt = apply_chat_template_for_generation(
        native_renderer,
        [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer", "reasoning_content": "PRIOR_THOUGHT"},
            {"role": "user", "content": "Next question"},
        ],
        reasoning_effort = "none",
        preserve_thinking = False,
    )
    assert "First answer" in prompt
    assert "PRIOR_THOUGHT" not in prompt
    assert prompt.endswith("<think></think>")


def test_jinja_renderer_keeps_its_none_effort_sentinel():
    from jinja2 import Environment
    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    class JinjaTokenizer:
        chat_template = (
            "{% if reasoning_effort == 'none' %}direct answer{% else %}thinking{% endif %}"
        )

        def apply_chat_template(self, messages, **kwargs):
            return Environment().from_string(self.chat_template).render(messages = messages, **kwargs)

    prompt = apply_chat_template_for_generation(
        JinjaTokenizer(),
        [{"role": "user", "content": "Hello"}],
        reasoning_effort = "none",
    )
    assert prompt == "direct answer"
