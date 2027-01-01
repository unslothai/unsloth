# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Packed GGUF completeness check covers persistent buffers (router score biases); derived buffers stay exempt."""

import types

import pytest
import torch
from torch import nn
from transformers5_loading import require_core_model_loading

from unsloth.models import gguf_packed as gp

pytest.importorskip("transformers.core_model_loading")


class _Router(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 8))
        self.register_buffer(name, torch.zeros(4))


class _Model(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.gate = _Router(name)
        self.register_buffer("rope_cache", torch.zeros(2), persistent = False)
        self.register_buffer("inv_freq", torch.zeros(2))


def _quantizer(names, arch = "llama"):
    from transformers.core_model_loading import WeightRenaming
    header = types.SimpleNamespace(
        architecture = arch,
        tensors = [types.SimpleNamespace(name = n) for n in names],
    )
    return types.SimpleNamespace(header = header, mapping = [WeightRenaming("^$", "")])


@pytest.mark.parametrize("name", ["e_score_correction_bias", "expert_bias", "any_new_table"])
def test_unfed_persistent_buffer_is_refused(name):
    with pytest.raises(NotImplementedError, match = name):
        gp._check_every_parameter_fed(_quantizer(["gate.weight"]), _Model(name))


@pytest.mark.parametrize("name", ["e_score_correction_bias", "expert_bias"])
def test_fed_buffer_loads(name):
    gp._check_every_parameter_fed(_quantizer(["gate.weight", f"gate.{name}"]), _Model(name))


def test_derived_and_non_persistent_buffers_are_not_required():
    model = _Model("expert_bias")
    model.register_buffer("position_ids", torch.arange(3))
    gp._check_every_parameter_fed(_quantizer(["gate.weight", "gate.expert_bias"]), model)


def test_arch_folded_patterns_exempt_buffers(monkeypatch):
    require_core_model_loading()  # the load hooks need the real module
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    model = _Model("expert_bias")
    hooks = gp._arch_load_hooks("qwen4exp")
    assert hooks is not None
    assert any("layer_multipliers" in p for p in hooks[1])
    model.model = nn.Module()
    model.model.ple_embedding = nn.Module()
    model.model.ple_embedding.register_buffer("layer_multipliers", torch.zeros(3))
    gp._check_every_parameter_fed(
        _quantizer(["gate.weight", "gate.expert_bias"], "qwen4exp"), model
    )
