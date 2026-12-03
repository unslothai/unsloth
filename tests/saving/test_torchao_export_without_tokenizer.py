# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao exports with no tokenizer (unslothai/unsloth#21259), CPU only."""

from __future__ import annotations

import importlib.util
import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None, reason = "require torchao"
)

import unsloth.save as save_mod


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    return LlamaForCausalLM(config).to(torch.bfloat16)


def _assert_torchao_checkpoint(path):
    with open(os.path.join(path, "config.json"), encoding = "utf-8") as f:
        assert "quantization_config" in json.load(f)
    assert not os.path.exists(os.path.join(path, "tokenizer_config.json"))


def test_save_pretrained_torchao_with_config_and_no_tokenizer(tmp_path):
    from torchao.quantization import Int8WeightOnlyConfig

    out = tmp_path / "model"
    save_mod.unsloth_save_pretrained_torchao(
        _tiny_llama(), str(out), torchao_config = Int8WeightOnlyConfig(version = 2)
    )
    _assert_torchao_checkpoint(f"{out}-torchao")


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_portable_torchao_export_with_no_tokenizer(tmp_path, kind):
    out = tmp_path / "model"
    result = save_mod._unsloth_save_torchao(
        _tiny_llama(), str(out), None, kind = kind, suffix = f"torchao-{kind}"
    )
    assert result == f"{out}-torchao-{kind}"
    _assert_torchao_checkpoint(result)
