# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""transformers 4 leaves the fused experts of Qwen3-VL-MoE random when an FP8 file has one tensor per expert."""

import json
import os
import sys

import pytest
import torch

pytest.importorskip("compressed_tensors")
import transformers
from safetensors.torch import save_file

if int(transformers.__version__.split(".")[0]) >= 5:
    pytest.skip("transformers 5 joins per-expert files", allow_module_level = True)
if not hasattr(transformers, "Qwen3VLMoeForConditionalGeneration"):
    pytest.skip("this transformers has no Qwen3-VL-MoE", allow_module_level = True)

from unsloth.models import packed_expert_loader as loader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import _FP8_ACT, _FP8_W, fp8_channel_tensors

E, H, I = 4, 64, 32


def _model():
    text = dict(
        vocab_size = 96,
        hidden_size = H,
        intermediate_size = 64,
        moe_intermediate_size = I,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 32,
        num_experts = E,
        num_experts_per_tok = 2,
        rope_scaling = {"rope_type": "default", "mrope_section": [4, 6, 6]},
    )
    vision = dict(
        depth = 1,
        hidden_size = 32,
        num_heads = 2,
        intermediate_size = 32,
        out_hidden_size = H,
        deepstack_visual_indexes = [0],
    )
    config = transformers.Qwen3VLMoeConfig(text_config = text, vision_config = vision)
    return transformers.Qwen3VLMoeForConditionalGeneration(config).to(torch.bfloat16)


def _write(model, path, per_expert):
    state = {}
    for name, value in model.state_dict().items():
        head, _, stack = name.rpartition(".experts.")
        if not per_expert or stack not in ("gate_up_proj", "down_proj"):
            state[name] = value.contiguous()
            continue
        for e in range(E):
            for proj in ("gate_proj", "up_proj") if stack == "gate_up_proj" else ("down_proj",):
                shape = (H, I) if proj == "down_proj" else (I, H)
                key = f"{head}.experts.{e}.{proj}"
                state[f"{key}.weight"], state[f"{key}.weight_scale"] = fp8_channel_tensors(
                    torch.randn(shape, dtype = torch.bfloat16)
                )
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["architectures"] = [type(model).__name__]
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "targets": ["re:.*experts\\.\\d+\\..*_proj$"],
                "weights": _FP8_W,
                "input_activations": _FP8_ACT,
                "format": "float-quantized",
            }
        },
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


@pytest.mark.parametrize("per_expert", [True, False])
def test_experts_that_would_be_random_are_refused(tmp_path, per_expert):
    loader.install_packed_expert_loading()
    source = _model()
    _write(source, str(tmp_path), per_expert)
    if per_expert:
        with pytest.raises(RuntimeError, match = "experts would be random"):
            type(source).from_pretrained(str(tmp_path), dtype = torch.bfloat16)
        return
    model = type(source).from_pretrained(str(tmp_path), dtype = torch.bfloat16)
    for (name, got), want in zip(model.named_parameters(), source.parameters()):
        assert torch.equal(got, want), name
