# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FP8 copy of a model whose experts Transformers splits again when it saves (OLMoE, Qwen3 MoE)."""

import types

import pytest
import torch

from unsloth.models import loader_utils


def _loaded(model, folder):
    """Transformers notes on a loaded model what it has to undo when it saves."""
    model.save_pretrained(folder)
    return type(model).from_pretrained(folder, torch_dtype = torch.bfloat16)


def _olmoe(hidden_size = 32):
    import transformers

    config = transformers.OlmoeConfig(
        vocab_size = 64,
        hidden_size = hidden_size,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_experts = 4,
    )
    model = transformers.OlmoeForCausalLM(config).to(torch.bfloat16)
    if not any(p.dim() == 3 for p in model.parameters()):
        pytest.skip("this Transformers keeps every expert as its own module")
    return model


def test_the_same_files_with_and_without_room(tmp_path):
    from safetensors.torch import load_file

    model = _loaded(_olmoe(), tmp_path / "source")
    size = sum(p.nbytes for p in model.parameters() if p.dim() == 3)
    before = {name: (p.data_ptr(), p.detach().clone()) for name, p in model.named_parameters()}
    model.save_pretrained(tmp_path / "card")
    assert not loader_utils._experts_split_in_host_ram(model, free = 2 * size)
    assert all(p.data_ptr() == before[name][0] for name, p in model.named_parameters())
    assert loader_utils._experts_split_in_host_ram(model, free = size)
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name][1])
        assert (p.data_ptr() == before[name][0]) == (p.dim() != 3), name
    model.save_pretrained(tmp_path / "host")
    card, host = (load_file(tmp_path / x / "model.safetensors") for x in ("card", "host"))
    assert card.keys() == host.keys()
    assert all(torch.equal(card[k], host[k]) for k in card)
    assert any("experts.0." in k for k in card)


def test_nothing_moves_without_expert_stacks_on_a_card(tmp_path):
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    assert not loader_utils._experts_split_in_host_ram(model, 0)
    model = _loaded(_olmoe(), tmp_path / "source")
    assert not loader_utils._experts_split_in_host_ram(model)  # nothing on a card


def test_stacks_that_are_saved_as_they_are_stay(tmp_path):
    import transformers

    config = transformers.GraniteMoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_local_experts = 4,
    )
    model = _loaded(transformers.GraniteMoeForCausalLM(config), tmp_path / "source")
    assert any(p.dim() == 3 for p in model.parameters())
    assert not loader_utils._experts_split_in_host_ram(model, free = 0)


def test_the_conversion_writes_the_moved_stacks(monkeypatch, tmp_path):
    """Through the whole conversion: Transformers ignores a state dict for a quantized model."""
    pytest.importorskip("torchao.quantization", exc_type = ImportError)
    import torchao.float8.inference as inference
    import torchao.quantization.quant_api as quant_api
    from transformers import AutoTokenizer, core_model_loading, modeling_utils

    for module in (inference, quant_api):
        for check in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
            if hasattr(module, check):
                monkeypatch.setattr(module, check, lambda: True)
    if not hasattr(core_model_loading, "revert_weight_conversion"):
        pytest.skip("this Transformers does not split experts")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path / "copies"))
    monkeypatch.setattr(loader_utils, "clean_gpu_cache", lambda: None)
    tokenizer = types.SimpleNamespace(save_pretrained = lambda path: None)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    (tmp_path / "copies").mkdir()
    _olmoe(hidden_size = 256).save_pretrained(tmp_path / "source")
    moved, split = [], []
    move, revert = (
        loader_utils._experts_split_in_host_ram,
        modeling_utils.revert_weight_conversion,
    )

    def recorded_move(model):
        assert move(model, free = 0)
        moved.extend(p.data_ptr() for p in model.parameters() if p.dim() == 3)

    def recorded_revert(model, state_dict):
        split.extend(v.data_ptr() for k, v in state_dict.items() if v.dim() == 3)
        return revert(model, state_dict)

    monkeypatch.setattr(loader_utils, "_experts_split_in_host_ram", recorded_move)
    monkeypatch.setattr(modeling_utils, "revert_weight_conversion", recorded_revert)
    loader_utils._offline_quantize_to_fp8(str(tmp_path / "source"), "row")
    assert moved and sorted(moved) == sorted(split)
