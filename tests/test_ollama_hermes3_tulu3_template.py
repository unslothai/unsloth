# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Hermes-3 gets the ChatML Ollama template and Tulu-3 is not given the Llama-3.1 one."""

import os
import runpy

import pytest

MAPPERS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "ollama_template_mappers.py",
)
MAPPER = runpy.run_path(MAPPERS_PATH)["MODEL_TO_OLLAMA_TEMPLATE_MAPPER"]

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


@pytest.mark.parametrize("name", HERMES3)
def test_hermes3_uses_chatml(name):
    # Hermes-3 is trained on ChatML (<|im_start|>), not the Llama-3.1 header format.
    assert MAPPER[name] == "chatml"
    assert MAPPER[name.lower()] == "chatml"


@pytest.mark.parametrize("name", TULU3)
def test_tulu3_is_not_given_the_llama31_template(name):
    # Tulu-3 uses <|user|>/<|assistant|>. No matching template exists, so skip rather than
    # write a Modelfile with the wrong prompt format and stop tokens.
    assert MAPPER.get(name) != "llama-3.1"
    assert MAPPER.get(name.lower()) != "llama-3.1"


def test_llama31_instruct_keeps_its_template():
    assert MAPPER["meta-llama/Llama-3.1-8B-Instruct"] == "llama-3.1"
