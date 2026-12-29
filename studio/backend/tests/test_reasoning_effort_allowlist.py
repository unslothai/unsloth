# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A template that enforces a reasoning_effort allowlist publishes it, and its raise reaches the client."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.llama_cpp import detect_reasoning_flags  # noqa: E402
import routes.inference as inference_routes  # noqa: E402


# The reasoning_effort block of unsloth/Mistral-Small-4-119B-2603's chat_template.jinja.
MISTRAL_SMALL_4_TEMPLATE = """
{%- set reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'none' %}
{%- if reasoning_effort not in ['none', 'high'] %}
    {{- raise_exception('reasoning_effort must be either "none" or "high"') }}
{%- endif %}
{%- set model_settings = '[MODEL_SETTINGS]{"reasoning_effort": "' + reasoning_effort + '"}[/MODEL_SETTINGS]' %}
{%- if message['role'] not in ['user', 'assistant'] %}
    {{- raise_exception('User message must have a string or a list of chunks in content') }}
{%- endif %}
"""

GPT_OSS_TEMPLATE = """
{%- if reasoning_effort is not defined %}
    {%- set reasoning_effort = "medium" %}
{%- endif %}
{{- "Reasoning: " + reasoning_effort + "\\n\\n" }}
"""

# llama-server's error body for the raise above, as returned by build b11985.
_MISTRAL_RAISE_BODY = json.dumps(
    {
        "error": {
            "code": 500,
            "message": (
                "\n------------\nWhile executing CallExpression at line 187, column 24 in source:\n"
                "...one', 'high'] %}↵    {{- raise_exception('reasoning_effort must be "
                'either "none"...\n                                           ^\n'
                'Error: Jinja Exception: reasoning_effort must be either "none" or "high"'
            ),
            "type": "server_error",
        }
    }
)


def _llama_500(message_body: str) -> RuntimeError:
    return RuntimeError(f"llama-server returned 500: {message_body}")


def test_enforced_allowlist_is_published():
    flags = detect_reasoning_flags(
        MISTRAL_SMALL_4_TEMPLATE, "unsloth/Mistral-Small-4-119B-2603-GGUF"
    )
    assert flags["reasoning_style"] == "reasoning_effort"
    assert flags["reasoning_effort_levels"] == ["none", "high"]


def test_allowlist_of_only_none_is_not_a_ladder():
    template = (
        "{%- if reasoning_effort not in ['none'] %}{{- raise_exception('off only') }}{%- endif %}"
    )
    assert detect_reasoning_flags(template)["reasoning_effort_levels"] == []


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (GPT_OSS_TEMPLATE, []),
        (
            "{%- if reasoning_effort == 'low' %}l{%- elif reasoning_effort == 'high' %}h{%- endif %}",
            ["low", "high"],
        ),
        # A membership branch that groups levels is not a guard: high stays offered.
        (
            "{%- if reasoning_effort in ['low', 'medium'] %}short"
            "{%- elif reasoning_effort == 'high' %}long{%- endif %}",
            ["low", "medium", "high"],
        ),
        # Raising on membership rejects the listed level, so it must not become the only choice.
        (
            "{%- if reasoning_effort in ['high'] %}{{- raise_exception('high is not supported') }}{%- endif %}"
            "{%- if reasoning_effort == 'low' %}l{%- endif %}",
            ["low", "high"],
        ),
        # `not in` without a raise only formats.
        (
            "{%- if reasoning_effort not in ['low', 'high'] %}default{%- endif %}"
            "{%- if reasoning_effort == 'medium' %}m{%- endif %}",
            ["low", "medium", "high"],
        ),
    ],
)
def test_templates_without_a_validation_guard_keep_the_scan(template, expected):
    assert detect_reasoning_flags(template)["reasoning_effort_levels"] == expected


def test_allowlist_ignores_levels_quoted_elsewhere():
    template = (
        "{%- if tool_choice == 'none' %}{%- endif %}"
        "{%- if reasoning_effort not in ['low', 'medium', 'high'] %}"
        "{{- raise_exception('unsupported reasoning_effort') }}{%- endif %}"
    )
    assert detect_reasoning_flags(template)["reasoning_effort_levels"] == ["low", "medium", "high"]


def _gguf_backend(template: str):
    from core.inference.llama_cpp import LlamaCppBackend

    backend = object.__new__(LlamaCppBackend)
    flags = detect_reasoning_flags(template)
    backend._supports_reasoning = flags["supports_reasoning"]
    backend._reasoning_always_on = flags["reasoning_always_on"]
    backend._reasoning_style = flags["reasoning_style"]
    backend._reasoning_effort_levels = flags["reasoning_effort_levels"]
    backend._supports_preserve_thinking = False
    backend._chat_template = template
    return backend


@pytest.mark.parametrize(
    ("enable_thinking", "effort", "expected"),
    [
        (None, "low", "high"),
        (None, "medium", "high"),
        (None, "minimal", "high"),
        (None, "max", "high"),
        (None, "xhigh", "high"),
        (None, "none", "none"),
        (True, None, "high"),
        (False, None, "none"),
    ],
)
def test_gguf_request_effort_is_fitted_to_the_allowlist(enable_thinking, effort, expected):
    backend = _gguf_backend(MISTRAL_SMALL_4_TEMPLATE)
    assert backend._request_reasoning_kwargs(enable_thinking, effort, None) == {
        "reasoning_effort": expected
    }


def test_gguf_launch_default_with_thinking_off_is_none():
    backend = _gguf_backend(MISTRAL_SMALL_4_TEMPLATE)
    assert backend._reasoning_kwargs(False) == {"reasoning_effort": "none"}
    assert backend._reasoning_kwargs(True, "medium") == {"reasoning_effort": "high"}


def test_gguf_effort_without_an_allowlist_passes_through():
    backend = _gguf_backend(GPT_OSS_TEMPLATE)
    assert backend._request_reasoning_kwargs(None, "low", None) == {"reasoning_effort": "low"}
    assert backend._request_reasoning_kwargs(False, None, None) == {"reasoning_effort": "low"}


@pytest.mark.parametrize("off, hybrid", [("no_think", False), ("off", False), ("off", True)])
def test_guarded_template_uses_its_off_spelling(off, hybrid):
    if off == "no_think":
        template = (
            "{% if reasoning_effort is not defined %}{% set reasoning_effort = 'no_think' %}"
            "{% elif reasoning_effort not in ['high', 'low', 'no_think'] %}"
            "{% if reasoning_effort is none %}{{ raise_exception('none') }}"
            "{% else %}{{ raise_exception('effort') }}{% endif %}{% endif %}"
        )
    else:
        template = (
            "{% if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') %}"
            "{{ raise_exception('effort') }}{% endif %}"
        )
    backend = _gguf_backend(template + ("{{ enable_thinking }}" if hybrid else ""))
    levels = ["low", "high"] if off == "no_think" else ["low", "high", "xhigh"]
    assert backend.reasoning_effort_levels == levels
    off_cases = [(False, "none", off), (False, None, off), (None, "none", off)]
    for enabled, effort, expected in [*off_cases, (True, "high", "high")]:
        kwargs = backend._request_reasoning_kwargs(enabled, effort)
        thinking = expected == "high"
        gate = {"enable_thinking": thinking} if hybrid else {}
        assert kwargs == {"reasoning_effort": expected, **gate}
        assert inference_routes._resolved_kwargs_think(backend, kwargs) == thinking


# Inkling 2's effort dial and thinking channel; its template never reads enable_thinking.
INKLING2_EFFORT_TEMPLATE = """
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9} -%}
{{- "Thinking effort level: " ~ effort_map[reasoning_effort or "high"] -}}
{%- for m in messages %}<|message_model|><|content_thinking|>{{ m['content'] }}<|end_message|>{% endfor %}
"""


def test_gguf_thinking_off_takes_inklings_none_level():
    backend = _gguf_backend(INKLING2_EFFORT_TEMPLATE)
    assert backend._request_reasoning_kwargs(False, None, None) == {"reasoning_effort": "none"}
    assert backend._reasoning_kwargs(False) == {"reasoning_effort": "none"}
    # A quoted "none" elsewhere is no off switch, so other ladders keep the smallest budget.
    other = _gguf_backend(INKLING2_EFFORT_TEMPLATE.replace("<|content_thinking|>", ""))
    assert other._request_reasoning_kwargs(False, None, None) == {"reasoning_effort": "low"}


def test_transformers_and_mlx_render_turn_inkling_thinking_off():
    from jinja2 import Environment

    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    class _Tokenizer:
        chat_template = INKLING2_EFFORT_TEMPLATE

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize = False,
            add_generation_prompt = True,
            **kw,
        ):
            return Environment().from_string(self.chat_template).render(messages = messages, **kw)

    messages = [{"role": "user", "content": "hi"}]
    off = apply_chat_template_for_generation(_Tokenizer(), messages, enable_thinking = False)
    assert off.startswith("Thinking effort level: 0.0")
    on = apply_chat_template_for_generation(_Tokenizer(), messages, enable_thinking = True)
    assert on.startswith("Thinking effort level: 0.9")
    high = apply_chat_template_for_generation(_Tokenizer(), messages, reasoning_effort = "high")
    assert high.startswith("Thinking effort level: 0.9")

    class _NoEnableThinking(_Tokenizer):
        def apply_chat_template(self, messages, **kw):
            if "enable_thinking" in kw:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            return super().apply_chat_template(messages, **kw)

    off = apply_chat_template_for_generation(_NoEnableThinking(), messages, enable_thinking = False)
    assert off.startswith("Thinking effort level: 0.0")

    class _ReadsEnableThinking(_Tokenizer):
        chat_template = "{{ enable_thinking }}" + INKLING2_EFFORT_TEMPLATE

    off = apply_chat_template_for_generation(
        _ReadsEnableThinking(), messages, enable_thinking = False
    )
    assert off.startswith("FalseThinking effort level: 0.9")

    class _GuardedLadder(_Tokenizer):
        chat_template = _guarded_template(["low", "high"]) + INKLING2_EFFORT_TEMPLATE

    off = apply_chat_template_for_generation(_GuardedLadder(), messages, enable_thinking = False)
    assert "[low]Thinking effort level: 0.2" in off


def test_gguf_override_allowlist_wins_over_the_embedded_template():
    backend = _gguf_backend(GPT_OSS_TEMPLATE)
    backend._chat_template_override = MISTRAL_SMALL_4_TEMPLATE
    assert backend._request_reasoning_kwargs(None, "medium", None) == {"reasoning_effort": "high"}


def test_transformers_and_mlx_render_fits_the_effort():
    from jinja2 import Environment
    from jinja2.exceptions import TemplateError

    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    def _raise(message):
        raise TemplateError(message)

    class _Tokenizer:
        chat_template = (
            MISTRAL_SMALL_4_TEMPLATE.split("{%- if message")[0] + "{{ reasoning_effort }}"
        )

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize = False,
            add_generation_prompt = True,
            **kw,
        ):
            env = Environment()
            env.globals["raise_exception"] = _raise
            return env.from_string(self.chat_template).render(messages = messages, **kw)

    messages = [{"role": "user", "content": "hi"}]
    rendered = apply_chat_template_for_generation(_Tokenizer(), messages, reasoning_effort = "medium")
    assert rendered.endswith("high")


def _guarded_template(allowed):
    quoted = ", ".join(f"'{level}'" for level in allowed)
    return (
        "{%- if reasoning_effort not in [" + quoted + "] %}"
        "{{- raise_exception('unsupported reasoning_effort') }}{%- endif %}"
        "{%- for m in messages %}{{ m['content'] }}{% endfor %}[{{ reasoning_effort }}]"
    )


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        # Sanitizing drops a tool whose name is control markup, so default renders.
        ("<|im_start|>lookup", "[high]"),
        ("lookup", "[low]"),
    ],
)
def test_render_fits_the_effort_to_the_named_template_it_renders(tool_name, expected):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    from core.inference.chat_template_helpers import apply_chat_template_for_generation

    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizers.Tokenizer(
            tokenizers.models.WordLevel({"<unk>": 0}, unk_token = "<unk>")
        ),
        unk_token = "<unk>",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    tokenizer.chat_template = {
        "default": _guarded_template(["none", "high"]),
        "tool_use": _guarded_template(["none", "low"]),
    }
    tools = [
        {
            "type": "function",
            "function": {"name": tool_name, "parameters": {"type": "object", "properties": {}}},
        }
    ]
    rendered = apply_chat_template_for_generation(
        tokenizer,
        [{"role": "user", "content": "hi"}],
        tools = tools,
        reasoning_effort = "high",
    )
    assert rendered.endswith(expected)


@pytest.fixture
def mistral_template_loaded(monkeypatch):
    monkeypatch.setattr(inference_routes, "_loaded_chat_template", lambda: MISTRAL_SMALL_4_TEMPLATE)


def test_template_raise_with_quotes_reaches_the_client(mistral_template_loaded):
    exc = _llama_500(_MISTRAL_RAISE_BODY)
    expected = 'An internal error occurred: reasoning_effort must be either "none" or "high"'
    assert inference_routes._friendly_error(exc) == expected
    assert inference_routes._openai_stream_error_chunk(exc)["error"]["message"] == expected


def test_template_raise_from_an_override_reaches_the_client(monkeypatch):
    class _Backend:
        chat_template = (
            "{{ bos_token }}{% for message in messages %}{{ message['content'] }}{% endfor %}"
        )
        chat_template_override = MISTRAL_SMALL_4_TEMPLATE

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: _Backend())
    assert inference_routes._friendly_error(_llama_500(_MISTRAL_RAISE_BODY)) == (
        'An internal error occurred: reasoning_effort must be either "none" or "high"'
    )


def test_template_raise_without_quotes_still_reaches_the_client(mistral_template_loaded):
    body = json.dumps(
        {
            "error": {
                "code": 500,
                "message": "Error: Jinja Exception: User message must have a string or a list of chunks in content",
                "type": "server_error",
            }
        }
    )
    assert inference_routes._friendly_error(_llama_500(body)) == (
        "An internal error occurred: User message must have a string or a list of chunks in content"
    )


def test_server_text_not_in_the_template_stays_hidden(mistral_template_loaded):
    body = json.dumps(
        {
            "error": {
                "code": 500,
                "message": 'Error: Jinja Exception: failed to open "/home/user/secret/model.gguf"',
                "type": "server_error",
            }
        }
    )
    assert inference_routes._friendly_error(_llama_500(body)) == "An internal error occurred"


def test_undecodable_body_keeps_the_raw_text_cut(mistral_template_loaded):
    raw = "Jinja Exception: User message must have a string or a list of chunks in content\ntrailer"
    assert inference_routes._friendly_error(_llama_500(raw)) == (
        "An internal error occurred: User message must have a string or a list of chunks in content"
    )


# The reasoning_effort validator of meta-models/Muse-Glimmer-1.5-30B's chat_template.jinja (#24552).
MUSE_GLIMMER_TEMPLATE = """
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}
{%- endif -%}
{{- 'Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.' -}}
"""


def _render_with_raise(template: str, **kw) -> str:
    from jinja2 import Environment
    from jinja2.exceptions import TemplateError

    def _raise(message):
        raise TemplateError(message)

    env = Environment()
    env.globals["raise_exception"] = _raise
    return env.from_string(template).render(messages = [], **kw)


def test_dict_keyed_validator_is_the_allowlist():
    from core.inference.llama_cpp import _reasoning_effort_allowlist

    assert _reasoning_effort_allowlist(MUSE_GLIMMER_TEMPLATE) == ["low", "medium", "high", "xhigh"]
    flags = detect_reasoning_flags(MUSE_GLIMMER_TEMPLATE, "unsloth/Muse-Glimmer-1.5-30B-GGUF")
    assert flags["reasoning_effort_levels"] == ["low", "medium", "high", "xhigh"]


@pytest.mark.parametrize(
    ("enable_thinking", "effort", "expected"),
    [
        (None, "none", "low"),
        (None, "minimal", "low"),
        (None, "off", "low"),
        (None, "medium", "medium"),
        (None, "max", "xhigh"),
        (False, None, "low"),
        (True, None, "high"),
    ],
)
def test_muse_glimmer_never_receives_a_level_it_rejects(enable_thinking, effort, expected):
    backend = _gguf_backend(MUSE_GLIMMER_TEMPLATE)
    kwargs = backend._request_reasoning_kwargs(enable_thinking, effort, None)
    assert kwargs == {"reasoning_effort": expected}
    assert _render_with_raise(MUSE_GLIMMER_TEMPLATE, **kwargs)
    assert backend._reasoning_kwargs(False) == {"reasoning_effort": "low"}


@pytest.mark.parametrize(
    "guard",
    [
        "{%- if reasoning_effort not in ['low', 'high'] %}",
        "{%- if reasoning_effort not in ('low', 'high') %}",
        "{%- if reasoning_effort not in {'low', 'high'} %}",
        "{%- if reasoning_effort not in {'low': 1, 'high': 2} %}",
        "{%- set allowed = ['low', 'high'] %}{%- if reasoning_effort not in allowed %}",
        "{%- set allowed = {'low': 1, 'high': 2} %}{%- if reasoning_effort not in allowed.keys() %}",
        "{%- set allowed = ('low', 'high') %}{%- if not reasoning_effort in allowed %}",
        "{%- set allowed = {'low': 'l', 'high': 'h'} %}"
        "{%- if not (reasoning_effort is string and reasoning_effort in allowed) %}",
    ],
)
def test_common_validator_shapes_parse(guard):
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    template = guard + "{{- raise_exception('unsupported reasoning_effort') }}{%- endif %}"
    assert _reasoning_effort_allowlist(template) == ["low", "high"]
    assert _fit_reasoning_effort_to_template(template, "none") == "low"
    assert _fit_reasoning_effort_to_template(template, "medium") == "low"
    assert _fit_reasoning_effort_to_template(template, "xhigh") == "high"


# The allowed set comes from outside the template, so it cannot be read.
UNPARSEABLE_VALIDATOR_TEMPLATE = """
{%- if reasoning_effort not in allowed_efforts | default([]) %}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) }}
{%- endif %}
{%- if reasoning_effort == 'high' %}deep{%- elif reasoning_effort == 'low' %}quick{%- endif %}
"""


def test_unparseable_validator_omits_levels_it_never_names():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )
    from core.inference.chat_template_helpers import fit_reasoning_kwargs

    tpl = UNPARSEABLE_VALIDATOR_TEMPLATE
    assert _reasoning_effort_allowlist(tpl) == []
    # Levels the template quotes are kept; ones it never names are left out instead of sent.
    assert _fit_reasoning_effort_to_template(tpl, "high") == "high"
    assert _fit_reasoning_effort_to_template(tpl, "low", thinking_off = True) == "low"
    assert _fit_reasoning_effort_to_template(tpl, "none") is None
    assert _fit_reasoning_effort_to_template(tpl, "xhigh") is None

    backend = _gguf_backend(tpl)
    assert not backend._request_reasoning_kwargs(None, "none", None)
    assert backend._request_reasoning_kwargs(None, "high", None) == {"reasoning_effort": "high"}
    for enable_thinking in (None, True, False):
        assert backend._request_reasoning_kwargs(enable_thinking, "minimal", None) == {
            "reasoning_effort": "low"
        }

    class _Tokenizer:
        chat_template = tpl

    assert fit_reasoning_kwargs(_Tokenizer(), {"reasoning_effort": "none"}) == {}
    assert fit_reasoning_kwargs(_Tokenizer(), {"reasoning_effort": "high"}) == {
        "reasoning_effort": "high"
    }


def test_existing_list_guard_is_unchanged():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    assert _reasoning_effort_allowlist(MISTRAL_SMALL_4_TEMPLATE) == ["none", "high"]
    assert _fit_reasoning_effort_to_template(MISTRAL_SMALL_4_TEMPLATE, "none") == "none"
    assert _fit_reasoning_effort_to_template(MISTRAL_SMALL_4_TEMPLATE, "medium") == "high"
    # No validator: every level still passes through untouched.
    for effort in ("none", "low", "xhigh", "max"):
        assert _fit_reasoning_effort_to_template(GPT_OSS_TEMPLATE, effort) == effort


def test_nonliteral_reassignment_makes_the_set_unreadable():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    tpl = (
        "{%- set levels = ['low', 'medium', 'high'] -%}\n"
        "{%- set levels = allowed_levels -%}\n"
        "{%- if reasoning_effort not in levels -%}{{ raise_exception('bad') }}{%- endif -%}"
    )
    assert _reasoning_effort_allowlist(tpl) == []
    assert _fit_reasoning_effort_to_template(tpl, "xhigh") is None
    literal_last = tpl.replace("allowed_levels", "['low', 'high']")
    assert _reasoning_effort_allowlist(literal_last) == ["low", "high"]


@pytest.mark.parametrize(
    "guard",
    [
        # The negation applies to a flag, so this is a denylist under a condition, not an allowlist.
        "{%- if not enable_thinking and reasoning_effort in ['high'] %}",
        "{%- set allowed = ['low', 'high'] %}"
        "{%- if reasoning_effort not in allowed | reject('equalto', 'low') | list %}",
        "{%- if reasoning_effort not in ['low'] + ['high'] %}",
    ],
)
def test_partially_readable_guards_are_not_allowlists(guard):
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    template = guard + "{{- raise_exception('bad') }}{%- endif %}{{ 'low' }}{{ 'high' }}"
    assert _reasoning_effort_allowlist(template) == []
    assert _fit_reasoning_effort_to_template(template, "low") == "low"
    assert _fit_reasoning_effort_to_template(template, "high") == "high"


def test_allowlist_after_a_denylist_guard_is_found():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    template = (
        "{%- if reasoning_effort in ['max'] %}{{- raise_exception('no max') }}{%- endif %}"
        "{%- if reasoning_effort not in ['low', 'high'] %}{{- raise_exception('bad') }}{%- endif %}"
    )
    assert _reasoning_effort_allowlist(template) == ["low", "high"]
    assert _fit_reasoning_effort_to_template(template, "none") == "low"


def test_assignment_in_a_closed_loop_scope_is_unreadable():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    template = (
        "{%- set allowed = ['high'] %}"
        "{%- for message in messages %}{%- set allowed = ['low'] %}{%- endfor %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
        "{{ 'high' }}"
    )
    assert _reasoning_effort_allowlist(template) == []
    assert _fit_reasoning_effort_to_template(template, "high") == "high"
    # The guard inside the same loop as the assignment still sees it.
    same_scope = (
        "{%- for message in messages %}{%- set allowed = ['low', 'high'] %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
        "{%- endfor %}"
    )
    assert _reasoning_effort_allowlist(same_scope) == ["low", "high"]


def test_conditional_assignment_is_unreadable():
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )

    template = (
        "{%- set allowed = ['high'] %}"
        "{%- if enable_thinking %}{%- set allowed = ['low'] %}{%- else %}{%- endif %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
        "{{ 'low' }}{{ 'high' }}"
    )
    assert _reasoning_effort_allowlist(template) == []
    assert _fit_reasoning_effort_to_template(template, "high") == "high"
    # An if that also encloses the guard only runs it when the assignment ran.
    enclosing = (
        "{%- if enable_thinking %}{%- set allowed = ['low', 'high'] %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
        "{%- endif %}"
    )
    assert _reasoning_effort_allowlist(enclosing) == ["low", "high"]
    for branch in ("{%- else %}", "{%- elif messages %}"):
        sibling = (
            "{%- set allowed = ['high'] %}"
            "{%- if tools %}{%- set allowed = ['low'] %}"
            + branch
            + "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
            "{%- endif %}"
        )
        assert _reasoning_effort_allowlist(sibling) == []
    for opener, closer in (
        ("{%- with %}", "{%- endwith %}"),
        ("{%- block body %}", "{%- endblock %}"),
    ):
        scoped = (
            "{%- set allowed = ['high'] %}"
            + opener
            + "{%- set allowed = ['low'] %}"
            + closer
            + "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
        )
        assert _reasoning_effort_allowlist(scoped) == []
    nested_else = (
        "{%- set allowed = ['low', 'high'] %}{%- if tools %}x{%- else %}y{%- endif %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}"
    )
    assert _reasoning_effort_allowlist(nested_else) == ["low", "high"]
    reopened = template.replace(
        "{%- if reasoning_effort", "{%- if messages %}{%- if reasoning_effort"
    )
    assert _reasoning_effort_allowlist(reopened + "{%- endif %}") == []


@pytest.mark.parametrize(
    "collection",
    [
        "[preferred | default('low')]",
        "['low', extra]",
        "{'low': 1, 'high': budget}",
        "('low', 'high' ~ suffix)",
    ],
)
def test_collections_with_expressions_are_unreadable(collection):
    from core.inference.llama_cpp import (
        _fit_reasoning_effort_to_template,
        _reasoning_effort_allowlist,
    )
    for template in (
        "{%- set allowed = " + collection + " %}"
        "{%- if reasoning_effort not in allowed %}{{- raise_exception('bad') }}{%- endif %}",
        "{%- if reasoning_effort not in "
        + collection
        + " %}{{- raise_exception('bad') }}{%- endif %}",
    ):
        template += "{{ 'high' }}"
        assert _reasoning_effort_allowlist(template) == []
        assert _fit_reasoning_effort_to_template(template, "high") == "high"


# The reasoning_effort block of unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF's chat template.
NEMOCHONK_TEMPLATE = """
{%- set effort = reasoning_effort | default('high', true) -%}
{%- if effort not in ['low', 'high', 'max'] -%}
    {{- raise_exception('reasoning_effort must be low, high or max') -}}
{%- endif -%}
{%- set settings = {'reasoning_effort': effort} -%}
{{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}
"""


@pytest.mark.parametrize(
    ("enable_thinking", "effort", "expected"),
    [
        # What a chat title sends.
        (False, "none", "low"),
        (None, "none", "low"),
        (None, "minimal", "low"),
        (None, "medium", "low"),
        (None, "high", "high"),
        (None, "xhigh", "max"),
        (None, "max", "max"),
        (False, None, "low"),
        (True, None, "high"),
    ],
)
def test_nemochonk_never_receives_a_level_it_rejects(enable_thinking, effort, expected):
    from core.inference.chat_template_helpers import fit_reasoning_kwargs

    backend = _gguf_backend(NEMOCHONK_TEMPLATE)
    assert backend._reasoning_effort_levels == ["low", "high", "max"]
    kwargs = backend._request_reasoning_kwargs(enable_thinking, effort, None)
    assert kwargs == {"reasoning_effort": expected}
    assert f'"{expected}"' in _render_with_raise(NEMOCHONK_TEMPLATE, **kwargs)

    class _Tokenizer:
        chat_template = NEMOCHONK_TEMPLATE

    if effort is not None:
        assert fit_reasoning_kwargs(_Tokenizer(), {"reasoning_effort": effort}) == kwargs


@pytest.mark.parametrize(
    "value",
    [
        "reasoning_effort",
        "reasoning_effort | default('high')",
        "reasoning_effort if reasoning_effort else 'high'",
        "reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high'",
    ],
)
def test_guard_on_a_copy_of_the_level_is_read(value):
    from core.inference.llama_cpp import _reasoning_effort_allowlist
    template = (
        "{%- set level = " + value + " %}"
        "{%- if level not in ['low', 'high'] %}{{- raise_exception('bad') }}{%- endif %}"
    )
    assert _reasoning_effort_allowlist(template) == ["low", "high"]


@pytest.mark.parametrize(
    "template",
    [
        # Mapped first, so the checked names are not the request's.
        "{%- set level = reasoning_effort | upper %}{%- if level not in ['low'] %}",
        # Reassigned before the check.
        "{%- set level = reasoning_effort %}{%- set level = mode %}{%- if level not in ['low'] %}",
        # Copied on one path only.
        "{%- if tools %}{%- set level = reasoning_effort %}{%- endif %}{%- if level not in ['low'] %}",
        # Another object's field with the same name.
        "{%- set level = reasoning_effort %}{%- if message.level not in ['low'] %}",
    ],
)
def test_guard_on_another_value_is_not_the_allowlist(template):
    from core.inference.llama_cpp import _reasoning_effort_allowlist
    template += "{{- raise_exception('bad') }}{%- endif %}"
    assert _reasoning_effort_allowlist(template) == []
