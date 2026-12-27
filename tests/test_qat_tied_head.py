# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A head tied to its embedding is saved in 16 bits, so QAT must not train with a rounded copy of it."""

import copy

import pytest
import torch

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

import unsloth  # noqa: F401,E402
from unsloth.models._utils import (  # noqa: E402
    _merged_torchao_config_for_peft_qat,
    _prepare_model_for_qat,
)

LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _model(tied = True, **lora):
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 64,
        tie_word_embeddings = tied,
    )
    model = transformers.Qwen3ForCausalLM(config)
    return peft.get_peft_model(model, peft.LoraConfig(r = 8, target_modules = LAYERS, **lora))


def _prepare(
    model,
    scheme,
    mode = "auto",
):
    try:
        return _prepare_model_for_qat(model, scheme, lora_mode = mode)
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"{scheme} QAT unavailable here: {exc}")


def _rounds(module):
    return "FakeQuantized" in type(module).__name__


def _rounded_layers(model):
    return sum(_rounds(m) for m in model.modules())


@pytest.mark.parametrize("mode", ["auto", "base"])
@pytest.mark.parametrize("scheme", ["int4", "int8", "cactus", "fp8-int4", "fp8-fp8"])
def test_a_tied_head_trains_with_the_table_that_is_saved(scheme, mode):
    model = _prepare(_model(), scheme, mode)
    head = model.get_output_embeddings()
    assert not _rounds(head)
    assert head.weight is model.get_input_embeddings().weight
    assert _rounded_layers(model) == len(LAYERS)
    skipped = _merged_torchao_config_for_peft_qat(copy.deepcopy(model)).modules_to_not_convert
    assert "lm_head" in skipped and not any("proj" in name for name in skipped)
    hidden = torch.randn(3, 128)
    assert torch.equal(head(hidden), hidden @ model.get_input_embeddings().weight.T)


@pytest.mark.parametrize("scheme", ["int4", "int8"])
def test_a_head_of_its_own_is_still_rounded(scheme):
    model = _prepare(_model(tied = False), scheme)
    assert _rounds(model.get_output_embeddings())
    assert _rounded_layers(model) == len(LAYERS) + 1


def test_int8_int4_unties_the_head_and_still_rounds_it():
    assert _rounds(_prepare(_model(), "int8-int4").get_output_embeddings())


def test_the_old_behaviour_is_a_switch_away(monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_QUANTIZE_TIED_HEAD", "1")
    assert _rounds(_prepare(_model(), "int4").get_output_embeddings())
