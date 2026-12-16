# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Mistral's Nemo card: "Mistral Nemo requires smaller temperatures. We recommend to use a temperature of 0.3." """

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


NEMO_IDS = [
    "unsloth/Mistral-Nemo-Instruct-2407-GGUF",
    "unsloth/Mistral-Nemo-Instruct-2407-GGUF:Q4_K_M",
    "bartowski/Mistral-Nemo-Instruct-2407-GGUF",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "unsloth/Mistral-Nemo-Instruct-2407",
    "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
    "/data/models/Mistral-Nemo-Instruct-2407-GGUF/Mistral-Nemo-Instruct-2407.Q4_K_M.gguf",
]


def _resolve(model_id):
    from utils.inference.inference_config import load_inference_config

    return load_inference_config(model_id)


@pytest.mark.parametrize("model_id", NEMO_IDS)
def test_every_nemo_id_shape_resolves_to_the_card_temperature(model_id):
    assert _resolve(model_id)["temperature"] == 0.3


def test_other_mistral_families_are_untouched():
    assert _resolve("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF")["temperature"] == 0.15
    assert _resolve("unsloth/Mistral-Large-Instruct-2407-GGUF")["temperature"] == 0.7
