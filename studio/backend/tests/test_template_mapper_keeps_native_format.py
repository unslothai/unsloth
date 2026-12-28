# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A mapper row replaces the checkpoint's own chat template. Qwen3-Coder (XML tool calls) and
Mistral-Nemo / Mistral-Small 2501+ (Tekken [INST] spacing, [SYSTEM_PROMPT]) ship a different format
from the row they were mapped to, so their own template has to survive."""

import pytest

from utils.datasets.model_mappings import MODEL_TO_TEMPLATE_MAPPER

NATIVE_FORMAT_MODELS = [
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "unsloth/Qwen3-Coder-30B-A3B-Instruct",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
    "mistralai/Mistral-Small-24B-Instruct-2501",
    "unsloth/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
]


@pytest.mark.parametrize("name", NATIVE_FORMAT_MODELS)
def test_a_model_with_its_own_format_is_not_mapped(name):
    assert name not in MODEL_TO_TEMPLATE_MAPPER
    assert name.lower() not in MODEL_TO_TEMPLATE_MAPPER


def test_models_whose_format_matches_keep_their_rows():
    assert MODEL_TO_TEMPLATE_MAPPER["mistralai/mistral-7b-instruct-v0.3"] == "mistral"
    assert MODEL_TO_TEMPLATE_MAPPER["mistralai/mistral-small-instruct-2409"] == "mistral"
    assert MODEL_TO_TEMPLATE_MAPPER["qwen/qwen3-4b-instruct-2507"] == "qwen3-instruct"
