# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An INT8 compressed-tensors model whose layers do not all fit in memory loads and answers right."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_offloaded_compressed_tensors_layers as layers  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = str)
def test_an_int8_layer_on_disk_answers_like_one_in_memory(tmp_path, dtype):
    path = layers._checkpoint(tmp_path, "int8")
    in_memory = layers._logits(layers._load(path, dtype))
    model = layers._load(
        path, dtype, device_map = layers.ONE_LAYER, offload_folder = str(tmp_path / "offload")
    )
    assert model.model.layers[1].self_attn.q_proj.weight.is_meta
    assert torch.equal(layers._logits(model), in_memory)


def test_other_weights_are_initialized_as_before():
    initialization = pytest.importorskip("transformers.initialization")
    torch.manual_seed(0)
    expected = torch.empty(4, 4).normal_(0.0, 0.02)
    torch.manual_seed(0)
    assert torch.equal(initialization.normal_(torch.empty(4, 4), std = 0.02), expected)


@pytest.mark.parametrize("name", ["normal_", "trunc_normal_", "xavier_normal_", "kaiming_normal_"])
def test_only_integers_without_memory_are_skipped(name):
    init = getattr(pytest.importorskip("transformers.initialization"), name)
    on_disk = torch.empty(4, 4, dtype = torch.int8, device = "meta")
    assert init(on_disk) is on_disk
    with pytest.raises((RuntimeError, NotImplementedError)):
        init(torch.empty(4, 4, dtype = torch.int8))


@pytest.mark.parametrize("on_disk", [False, True])
def test_an_int8_weight_missing_in_the_checkpoint_is_not_made_up(tmp_path, on_disk):
    pytest.importorskip("transformers.initialization")
    from safetensors.torch import load_file, save_file

    path = layers._checkpoint(tmp_path, "int8")
    file = str(tmp_path / "model.safetensors")
    tensors = load_file(file)
    del tensors["model.layers.1.self_attn.q_proj.weight"]
    save_file(tensors, file, metadata = {"format": "pt"})
    kwargs = {"device_map": layers.ONE_LAYER, "offload_folder": str(tmp_path / "offload")}
    with pytest.raises((RuntimeError, NotImplementedError)):
        layers._load(path, torch.bfloat16, **(kwargs if on_disk else {}))
