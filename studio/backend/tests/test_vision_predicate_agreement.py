# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The three vision predicates (raw config.json, config object, transformers-5 sidecar) must agree. A latest-tier
probe replaces a raw False with the sidecar's answer, so a disagreement flips a text model to the vision path."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from utils.models import model_config as mc

CASES = [
    # (config.json, is vision)
    ({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "vision_config": None}, False),
    ({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "vision_config": {}}, False),
    (
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "projector_config": None},
        False,
    ),
    ({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, False),
    (
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vision_config": {"hidden_size": 8},
        },
        True,
    ),
    # mlx-vlm conversions add an empty vision_config to every model, LFM3-Audio included.
    (
        {
            "model_type": "lfm3_audio",
            "architectures": ["Lfm3AudioForConditionalGeneration"],
            "vision_config": {},
        },
        False,
    ),
    (
        {
            "model_type": "lfm3_omni",
            "architectures": ["Lfm3OmniForConditionalGeneration"],
            "vision_config": {"hidden_size": 8},
        },
        True,
    ),
    (
        {
            "model_type": "qwen3_omni_moe",
            "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
            "vision_config": {},
        },
        True,
    ),
    # A multimodal class with an empty sub-config is still a VLM (Qwen3-Omni, Molmo2 ship them).
    ({"model_type": "custom_mm", "architectures": ["CustomMMModel"], "vision_config": {}}, True),
    (
        {"model_type": "custom_mm", "architectures": ["CustomMMModel"], "image_token_index": None},
        True,
    ),
]


def _raw(cfg):
    with patch.object(mc, "_read_raw_config_json", return_value = cfg):
        return mc._raw_config_has_vision_config("org/model")


def _sidecar_is_vlm():
    namespace = {}
    exec(mc._build_vision_check_inline_helpers(), namespace)
    return namespace["_is_vlm"]


@pytest.mark.parametrize("cfg, expected", CASES)
def test_raw_object_and_sidecar_predicates_agree(cfg, expected):
    obj = SimpleNamespace(**cfg)
    assert _raw(cfg) is expected
    assert mc._is_vlm(obj) is expected
    assert _sidecar_is_vlm()(obj) is expected


def test_transformers_config_with_null_vision_field_is_text():
    from transformers import LlamaConfig

    config = LlamaConfig(
        vocab_size = 32,
        hidden_size = 8,
        num_hidden_layers = 1,
        num_attention_heads = 1,
        intermediate_size = 16,
        architectures = ["LlamaForCausalLM"],
        vision_config = None,
    )
    assert hasattr(config, "vision_config")
    assert mc._is_vlm(config) is False
    assert _sidecar_is_vlm()(config) is False
    assert _raw(config.to_dict()) is False
