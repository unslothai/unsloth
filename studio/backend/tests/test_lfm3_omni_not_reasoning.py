# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.inference.llama_cpp import detect_reasoning_flags

# The branches LFM3-Omni's template has, with the empty block it opens every answer with.
TEMPLATE = (
    "{%- set preserve_thinking = preserve_thinking | default(false) -%}"
    "{%- if enable_thinking -%}<think>{%- else -%}<think></think>{%- endif -%}"
)


@pytest.mark.parametrize(
    "model",
    [
        "LiquidAI/LFM3-Omni-2B",
        "unsloth/LFM3-Omni-2B-GGUF",
        "C:\\hf\\hub\\models--LiquidAI--LFM3-Omni-2B\\snapshots\\0a1b2c",
    ],
)
def test_lfm3_omni_offers_no_thinking(model):
    flags = detect_reasoning_flags(TEMPLATE, model)
    assert flags["supports_reasoning"] is False
    assert flags["reasoning_always_on"] is False
    assert flags["supports_preserve_thinking"] is False


@pytest.mark.parametrize("model", ["LiquidAI/LFM3-Audio-2B", "unsloth/Qwen4-35B-A3B", None])
def test_the_same_template_still_reasons_for_other_models(model):
    assert detect_reasoning_flags(TEMPLATE, model)["supports_reasoning"] is True
