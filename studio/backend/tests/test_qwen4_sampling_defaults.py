# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


EXPECTED = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
}

QWEN4_IDS = [
    "org/qwen4-test",
    "org/qwen4-test-gguf",
    "org/qwen4_moe-test",
    "org/qwen4-test-gguf:variant",
    "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    "qwen4",
]

PRESERVE_TEMPLATE = (
    "{%- for message in messages %}{{- message.content }}{%- endfor %}\n"
    "{%- if enable_thinking is defined and enable_thinking %}{{- '<think>' }}{%- endif %}\n"
    "{%- for m in messages %}{%- if preserve_thinking is undefined or preserve_thinking %}"
    "{{- m.reasoning_content }}{%- endif %}{%- endfor %}"
)


def _resolve(model_id):
    from utils.inference.inference_config import load_inference_config
    return load_inference_config(model_id)


@pytest.mark.parametrize("model_id", QWEN4_IDS)
def test_every_id_shape_resolves_to_recommended_sampling(model_id):
    config = _resolve(model_id)
    # repetition_penalty is manual-only, so only the JSON carries it.
    for key, want in EXPECTED.items():
        if key == "repetition_penalty":
            continue
        assert config[key] == want, f"{model_id}: {key} was {config[key]}, expected {want}"


def test_family_entry_is_registered_in_patterns():
    path = _backend_root / "assets" / "configs" / "inference_defaults.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    assert data["families"]["qwen4"] == EXPECTED
    patterns = data["patterns"]
    assert "qwen4" in patterns
    idx = patterns.index("qwen4")
    assert not any(p in "qwen4" for p in patterns[:idx])
    assert not any("qwen4" in p for p in patterns if p != "qwen4")


def test_family_lookup_is_case_insensitive_and_org_stripped():
    from utils.inference.inference_config import get_family_inference_params

    params = get_family_inference_params("ORG/QWEN4_MOE")
    assert params.get("temperature") == 1.0
    assert params.get("top_p") == 0.95


def test_unrelated_families_are_untouched():
    from utils.inference.inference_config import get_family_inference_params

    assert get_family_inference_params("org/qwen3.8-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwen3.8-test")["presence_penalty"] == 1.5
    assert get_family_inference_params("org/qwen3-4b-test")["temperature"] == 0.6
    assert get_family_inference_params("org/qwen3.6-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwen2.5-test")["temperature"] == 0.7
    assert get_family_inference_params("org/qwq-test")["temperature"] == 0.6


@pytest.mark.parametrize(
    "model_id",
    [
        "org/qwen4-test-gguf",
        "org/qwen4_moe-test",
        "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    ],
)
def test_qwen4_defaults_preserve_thinking_on(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(PRESERVE_TEMPLATE, model_id)
    assert flags["supports_preserve_thinking"] is True
    assert flags["preserve_thinking_default"] is True


def test_preserve_thinking_default_follows_the_template_not_the_name():
    from core.inference.llama_cpp import detect_reasoning_flags

    drops = PRESERVE_TEMPLATE.replace(
        "preserve_thinking is undefined or preserve_thinking", "preserve_thinking"
    )
    # Keeps the thoughts whatever the argument says, so there is nothing to turn on.
    fixed = PRESERVE_TEMPLATE.replace(
        "preserve_thinking is undefined or preserve_thinking", "true or preserve_thinking"
    )
    for model_id in ("org/qwen4-test-gguf", "org/qwen40-test", None):
        for template, on in (
            (PRESERVE_TEMPLATE, True),
            ("{{ bos_token + 'x' + eos_token }}" + PRESERVE_TEMPLATE, True),
            (drops, True),
            (fixed, False),
        ):
            flags = detect_reasoning_flags(template, model_id)
            assert flags["supports_preserve_thinking"] is True
            assert flags["preserve_thinking_default"] is on, (model_id, template)


EFFORT_TEMPLATE = (
    "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n"
    "{%- if enable_thinking is defined and enable_thinking %}{{- '<think>' }}{%- endif %}\n"
    "{%- if reasoning_effort == 'off' %}{%- elif reasoning_effort is defined and reasoning_effort not in ['xhigh', 'high', 'low'] %}"
    "{{- raise_exception('Supported efforts are xhigh, high, low and off.') }}{%- endif %}\n"
    "{%- for m in messages %}{%- if preserve_thinking is undefined or preserve_thinking %}"
    "{{- m.reasoning_content }}{%- endif %}{%- endfor %}"
)


@pytest.mark.parametrize(
    "model_id",
    [
        "org/qwen4-test-gguf",
        "org/qwen4-test-mlx-4bit",
        "/data/models/qwen4-test-gguf/qwen4-test.gguf",
        "C:\\models\\UD-Q4_K_XL\\qwen4-test-UD-Q4_K_XL-00001-of-00002.gguf",
        "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    ],
)
def test_qwen4_defaults_to_high_effort_with_preserve_on(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(EFFORT_TEMPLATE, model_id)
    assert flags["reasoning_style"] == "enable_thinking_effort"
    assert flags["reasoning_effort_levels"] == ["low", "high", "xhigh"]
    # Studio's global medium is not offered and would clamp down to low.
    assert flags["reasoning_effort_default"] == "high"
    assert flags["preserve_thinking_default"] is True


@pytest.mark.parametrize("model_id", ["org/qwen40-test", "org/qwen3-4b-test", "org/other-test"])
def test_effort_default_stays_family_scoped(model_id):
    from core.inference.llama_cpp import detect_reasoning_flags

    flags = detect_reasoning_flags(EFFORT_TEMPLATE, model_id)
    assert flags["reasoning_effort_levels"] == ["low", "high", "xhigh"]
    assert flags["reasoning_effort_default"] is None


def test_effort_default_needs_high_on_offer():
    from core.inference.llama_cpp import detect_reasoning_flags

    tpl = EFFORT_TEMPLATE.replace("'xhigh', 'high', 'low'", "'xhigh', 'medium', 'low'").replace(
        "else 'high'", "else 'medium'"
    )
    flags = detect_reasoning_flags(tpl, "org/qwen4-test-gguf")
    assert "high" not in flags["reasoning_effort_levels"]
    assert flags["reasoning_effort_default"] is None


LOW_BIT = {"min_p": 0.01, "presence_penalty": 1.5}


@pytest.mark.parametrize(
    "model_id, variant",
    [
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_M"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "iq2_xxs"),
        ("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S", None),
        ("/data/models/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf", None),
        ("C:\\models\\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", None),
    ],
)
def test_qwen4_low_bit_quants_get_loop_guard_sampling(model_id, variant):
    from utils.inference.inference_config import load_inference_config

    from utils.inference.inference_config import with_low_bit_sampling

    config = with_low_bit_sampling(load_inference_config(model_id), model_id, variant)
    for key, want in LOW_BIT.items():
        assert config[key] == want, f"{model_id} {variant}: {key} was {config[key]}"
    # The rest of the family recommendation is unchanged.
    for key in ("temperature", "top_p", "top_k"):
        assert config[key] == EXPECTED[key]


@pytest.mark.parametrize(
    "model_id, variant",
    [
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XS"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_M"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q2_K_XL"),
        ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL"),
        ("unsloth/Qwen4-35B-A3B-GGUF", None),
        ("unsloth/Qwen4-35B-A3B-MLX-4bit", None),
        ("/data/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", None),
        # Other families keep their own defaults even at the same quant.
        ("unsloth/Qwen3.6-35B-A3B-GGUF", "UD-IQ1_S"),
        ("unsloth/gemma-4-26b-a4b-it-GGUF", "UD-IQ2_XXS"),
    ],
)
def test_loop_guard_stays_scoped_to_qwen4_low_bit(model_id, variant):
    from utils.inference.inference_config import load_inference_config

    from utils.inference.inference_config import with_low_bit_sampling

    with_variant = with_low_bit_sampling(load_inference_config(model_id), model_id, variant)
    without = load_inference_config(model_id)
    assert with_variant == without


def test_request_sampling_uses_the_low_bit_recommendation():
    import utils.inference.inference_config as ic

    ic._recommended_sampling.cache_clear()
    got = ic.resolve_effective_sampling("unsloth/Qwen4-35B-A3B-GGUF", {}, variant = "UD-IQ1_S")
    assert got["min_p"] == 0.01 and got["presence_penalty"] == 1.5
    base = ic.resolve_effective_sampling("unsloth/Qwen4-35B-A3B-GGUF", {}, variant = "UD-Q4_K_XL")
    assert base["min_p"] == 0.0 and base["presence_penalty"] == 0.0
    model = "unsloth/Qwen4-35B-A3B-GGUF"
    for variant, min_p in [("UD-IQ1_S", 0.01), ("UD-Q4_K_XL", 0.0)]:
        off = ic.resolve_effective_sampling(model, {}, thinking = False, variant = variant)
        assert (off["temperature"], off["top_p"]) == (0.7, 0.8)
        assert (off["min_p"], off["presence_penalty"]) == (min_p, 1.5)
    # A client's explicit value still wins.
    explicit = ic.resolve_effective_sampling(
        "unsloth/Qwen4-35B-A3B-GGUF", {"presence_penalty": 0.0}, variant = "UD-IQ1_S"
    )
    assert explicit["presence_penalty"] == 0.0


def test_anthropic_and_defaults_route_pass_the_loaded_quant():
    """Every GGUF sampling resolver gets the loaded variant, so Hub loads of the low-bit quants are guarded on
    /v1/messages and the sampling-defaults route as on chat completions."""
    src = (_backend_root / "routes" / "inference.py").read_text(encoding = "utf-8")
    import re

    anthropic = src[src.index("_anthropic_sampling = resolve_effective_sampling(") :][:1200]
    assert "**_loaded_variant_kwargs(llama_backend)" in anthropic
    defaults = src[src.index("def _sampling_defaults_for(") :][:2500]
    assert re.search(
        r"resolve_effective_sampling\(model_id, \{\}, thinking = thinking, \*\*variant_kwargs\)",
        defaults,
    )


def test_loaded_variant_kwargs_ignores_non_string_variants():
    from types import SimpleNamespace
    from routes.inference import _loaded_variant_kwargs

    assert _loaded_variant_kwargs(SimpleNamespace(hf_variant = "UD-IQ1_S")) == {"variant": "UD-IQ1_S"}
    assert _loaded_variant_kwargs(SimpleNamespace(hf_variant = None)) == {}
    assert _loaded_variant_kwargs(SimpleNamespace()) == {}
    assert _loaded_variant_kwargs(SimpleNamespace(hf_variant = object())) == {}


def test_nested_template_aliases_do_not_change_request_reasoning():
    from pydantic import ValidationError

    from models.inference import ChatCompletionRequest
    from routes.inference import _normalize_chat_reasoning_controls

    body = {"model": "org/qwen4", "messages": [{"role": "user", "content": "hello"}]}
    for effort in ("off", "no_think"):
        request = ChatCompletionRequest(**body, chat_template_kwargs = {"reasoning_effort": effort})
        _normalize_chat_reasoning_controls(request)
        assert (request.enable_thinking, request.reasoning_effort) == (None, None)
    request = ChatCompletionRequest(**body, reasoning_effort = "none")
    _normalize_chat_reasoning_controls(request)
    assert (request.enable_thinking, request.reasoning_effort) == (False, "none")
    with pytest.raises(ValidationError, match = "reasoning_effort"):
        ChatCompletionRequest(**body, reasoning_effort = "off")


def test_a_template_that_keeps_only_the_thoughts_of_tool_turns_takes_its_own_default():
    from core.inference.chat_templates import load_bundled_chat_template
    from core.inference.llama_cpp import _template_replays_past_thought, detect_reasoning_flags

    template = load_bundled_chat_template("gemma-4.jinja")
    assert not _template_replays_past_thought(template, True)
    assert _template_replays_past_thought(template, True, tool_turn = True)
    flags = detect_reasoning_flags(template, "unsloth/gemma-4-31B-it-GGUF")
    assert flags["supports_preserve_thinking"] and not flags["preserve_thinking_default"]
    keeps = "{% for m in messages %}{% if m.tool_calls and (preserve_thinking is undefined or preserve_thinking) %}{{ m.reasoning_content }}{% endif %}{{ m.content }}{% endfor %}"
    assert detect_reasoning_flags(keeps, "m")["preserve_thinking_default"] is True
