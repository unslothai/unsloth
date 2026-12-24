# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""transformers 5.25 swaps in kernels from the Hub at every load. Through Unsloth only Mamba models, whose torch path
is a Python loop, still get them unasked."""

import pytest
import torch
import transformers
from packaging.version import Version
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    FalconMambaConfig,
    Gemma3TextConfig,
    LlamaConfig,
    modeling_utils,
)

import unsloth.models.loader  # noqa: F401  patches from_pretrained

ON_BY_DEFAULT = Version(transformers.__version__) >= Version("5.25")


def _config(name):
    if name == "falcon_mamba":
        return FalconMambaConfig(hidden_size = 16, num_hidden_layers = 1, state_size = 4, vocab_size = 32)
    shared = dict(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        vocab_size = 32,
        pad_token_id = 0,
    )
    if name == "gemma3":
        return Gemma3TextConfig(head_dim = 8, **shared)
    return LlamaConfig(num_labels = 1, **shared)


@pytest.fixture
def kernelized(monkeypatch, tmp_path):
    """Load through real transformers; True when it went on to fetch and bind Hub kernels."""

    def load(
        name,
        auto_model = AutoModelForCausalLM,
        **kwargs,
    ):
        auto_model.from_config(_config(name)).save_pretrained(tmp_path / name)
        calls = []
        monkeypatch.setattr(
            modeling_utils, "kernelize", lambda *args, **kwargs: calls.append(1), raising = False
        )
        auto_model.from_pretrained(tmp_path / name, dtype = torch.float32, **kwargs)
        return bool(calls)

    return load


@pytest.mark.parametrize("name", ["llama", "gemma3"])
def test_plain_load_binds_no_hub_kernels(monkeypatch, kernelized, name):
    monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    assert not kernelized(name)


def test_reward_model_load_binds_no_hub_kernels(monkeypatch, kernelized):
    monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    assert not kernelized("llama", AutoModelForSequenceClassification)


def test_mamba_keeps_transformers_default(monkeypatch, kernelized):
    monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    assert kernelized("falcon_mamba") == ON_BY_DEFAULT
    assert not kernelized("falcon_mamba", use_kernels = False)


@pytest.mark.skipif(not ON_BY_DEFAULT, reason = "Hub kernels are off by default in this transformers")
def test_the_users_choice_is_kept(monkeypatch, kernelized):
    monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    assert kernelized("llama", use_kernels = True)
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    assert kernelized("llama")
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    assert not kernelized("falcon_mamba")
