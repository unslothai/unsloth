# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Defaults sit in inference_defaults.json, so repo:variant, snapshot and .gguf paths all match."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


EXPECTED = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0}

# _repo_gguf_load_id can publish a snapshot path for a GGUF repo in a non-active cache root.
MUSE_GLIMMER_IDS = [
    "unsloth/Muse-Glimmer-30B-GGUF",
    "unsloth/Muse-Glimmer-30B",
    "unsloth/Muse-Glimmer-30B-unsloth-bnb-4bit",
    "meta-models/Muse-Glimmer-30B",
    "unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL",
    "/home/u/.cache/huggingface/hub/models--unsloth--Muse-Glimmer-30B-GGUF/snapshots/deadbeef",
    "/data/models/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
]


def _resolve(model_id):
    from utils.inference.inference_config import load_inference_config
    return load_inference_config(model_id)


@pytest.mark.parametrize("model_id", MUSE_GLIMMER_IDS)
def test_every_id_shape_resolves_to_published_sampling(model_id):
    config = _resolve(model_id)
    for key, want in EXPECTED.items():
        assert config[key] == want, f"{model_id}: {key} was {config[key]}, expected {want}"


def test_family_entry_is_registered_in_patterns():
    """get_family_inference_params iterates patterns, so a families-only entry never resolves."""
    import json

    path = _backend_root / "assets" / "configs" / "inference_defaults.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    assert "muse-glimmer" in data["families"]
    assert "muse-glimmer" in data["patterns"]


def test_family_lookup_is_case_insensitive_and_org_stripped():
    from utils.inference.inference_config import get_family_inference_params

    params = get_family_inference_params("unsloth/MUSE-GLIMMER-30B-GGUF")
    assert params.get("top_k") == 64
    assert params.get("temperature") == 1.0


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("/data/qwen3-test/Muse-Glimmer-30B-UD-Q4_K_XL.gguf", "muse-glimmer"),
        ("C:\\models\\qwen3\\Muse-Glimmer-30B-UD-Q4_K_XL.gguf", "muse-glimmer"),
        ("/data/qwen3/gemma-3-4b-it-Q4_K_M.gguf", "gemma-3"),
        ("/data/qwen3/Muse-Glimmer-30B-GGUF/UD-Q4_K_XL/model.gguf", "muse-glimmer"),
        ("/data/Qwen3-8B-GGUF/model.gguf", "qwen3"),
        ("/data/qwen3/my-finetune.gguf", "qwen3"),
        ("Muse-Glimmer-30B-GGUF\\model.gguf", "muse-glimmer"),
        ("Muse-Glimmer-30B-GGUF/model.gguf", "muse-glimmer"),
        ("Muse-Glimmer-30B\\checkpoint-500", "muse-glimmer"),
    ],
)
def test_the_file_name_outranks_the_folders_it_sits_in(model_id, family):
    from utils.inference.inference_config import get_inference_family
    assert get_inference_family(model_id) == family


@pytest.mark.parametrize("thinking", [None, True, False])
def test_a_qwen3_folder_does_not_give_another_model_the_thinking_table(thinking):
    from utils.inference.inference_config import resolve_effective_sampling

    def resolved(model_id):
        return resolve_effective_sampling(model_id, {}, thinking = thinking)

    name = "Muse-Glimmer-30B-UD-Q4_K_XL.gguf"
    assert resolved(f"/data/qwen3/{name}") == resolved(name)
    assert resolved("/data/Qwen3-8B-GGUF/model.gguf") == resolved("unsloth/Qwen3-8B-GGUF")


def test_top_k_is_within_the_api_bound():
    """Request validation caps top_k at 100, so a larger family default would be rejected."""
    from models.inference import ChatCompletionRequest

    field = ChatCompletionRequest.model_fields["top_k"]
    bounds = [m for m in field.metadata if hasattr(m, "le")]
    assert bounds, "top_k lost its upper bound"
    assert EXPECTED["top_k"] <= bounds[0].le


def test_unrelated_families_are_untouched():
    """Substring matching lets a new pattern shadow an existing one, so check its neighbours."""
    assert _resolve("unsloth/gemma-2-9b-it")["top_k"] == 64
    assert _resolve("unsloth/Llama-4-Scout-17B-16E-Instruct")["top_k"] == -1
    assert _resolve("unsloth/Qwen3-8B")["temperature"] == 0.6
    assert _resolve("unsloth/Kimi-K3-GGUF")["temperature"] == 1.0
