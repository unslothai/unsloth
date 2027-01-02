# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The global scale of NVFP4 weights exceeds float16 when the largest weight is small."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_offloaded_compressed_tensors_layers as layers  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids = str)
def test_small_nvfp4_weights_load_right(tmp_path, monkeypatch, dtype):
    make = layers.nvfp4_tensors
    monkeypatch.setattr(layers, "nvfp4_tensors", lambda weight: make(weight * 0.2))
    model = layers._load(layers._checkpoint(tmp_path, "nvfp4"), dtype)

    torch.manual_seed(0)
    plain = layers.transformers.Qwen2ForCausalLM(model.config).state_dict()
    proj = model.model.layers[1].self_attn.q_proj
    # The global scale is 448 * 6 / the largest weight.
    assert proj.weight_global_scale.item() > 65504
    assert proj.weight_global_scale.dtype == torch.float32

    layers._prepare_compressed_tensors_model(model)
    expected = plain["model.layers.1.self_attn.q_proj.weight"] * 0.2
    error = (proj.weight.float() - expected).norm() / expected.norm()
    assert error < 0.15
