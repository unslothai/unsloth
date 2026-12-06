# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Persistent buffers in the merged vLLM sync: root-level buffers of a PEFT-wrapped model, buffers shared
# by two modules, frozen buffers skipped after the first sync, and the async refit carrying them.

import copy
import os
import types

import pytest
import torch

import unsloth.models.rl as rl
import unsloth.models.rl_replacements as R

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
safetensors_torch = pytest.importorskip("safetensors.torch")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_imports_this_tree():
    assert os.path.abspath(R.__file__).startswith(_HERE), R.__file__


def _saved(model, path):
    model.save_pretrained(path, safe_serialization = True)
    out = {}
    for file in sorted(os.listdir(path)):
        if file.endswith(".safetensors"):
            out.update(safetensors_torch.load_file(os.path.join(path, file)))
    return out


def _llama(tmp_path, shared = False):
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config)
    scale = torch.randn(32)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.register_buffer("scale", scale if shared else scale + i, persistent = True)
    return model


def _lora(model, targets = ("q_proj", "v_proj")):
    torch.manual_seed(1)
    config = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = list(targets), init_lora_weights = False
    )
    return peft.get_peft_model(model, config)


def _streamed(model):
    return {name: tensor for name, tensor, _ in R._unsloth_vllm_iter_peft_merged(model)}


def test_root_buffer_of_peft_wrapped_model_is_sent():
    model = _llama(None)
    model.register_buffer("final_logits_bias", torch.randn(1, 64), persistent = True)
    model = _lora(model)
    streamed = _streamed(model)
    assert "final_logits_bias" in streamed
    torch.testing.assert_close(
        streamed["final_logits_bias"], model.base_model.model.final_logits_bias
    )


def test_vera_shared_projections_are_still_not_sent():
    model = _llama(None)
    config = peft.VeraConfig(r = 4, target_modules = ["q_proj", "v_proj"], save_projection = True)
    model = peft.get_peft_model(model, config)
    streamed = _streamed(model)
    assert not any("vera_" in name for name in streamed), [n for n in streamed if "vera_" in n]
    assert sum(name.endswith("mlp.scale") for name in streamed) == 2


def test_buffer_shared_by_two_modules_is_sent_under_both_names():
    model = _lora(_llama(None, shared = True))
    streamed = _streamed(model)
    names = sorted(n for n in streamed if n.endswith("mlp.scale"))
    assert names == ["model.layers.0.mlp.scale", "model.layers.1.mlp.scale"]


def _frozen_sync(owner, model, target):
    return R._UnslothVllmFrozenSync(owner, model, target)


def _sent(owner, model, target):
    sync = _frozen_sync(owner, model, target)
    return [n for n, t, p in R._unsloth_vllm_iter_peft_merged(model) if sync.keep(n, t, p)]


def test_frozen_sync_skips_unchanged_buffers_and_resends_mutated_ones(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS", raising = False)
    model = _lora(_llama(None))
    owner, target = types.SimpleNamespace(), object()
    first = _sent(owner, model, target)
    assert {"model.layers.0.mlp.scale", "model.layers.1.mlp.scale"} <= set(first)
    second = _sent(owner, model, target)
    assert not any(n.endswith("mlp.scale") for n in second), second
    with torch.no_grad():
        model.base_model.model.model.layers[1].mlp.scale.add_(1.0)
    third = _sent(owner, model, target)
    assert [n for n in third if n.endswith("mlp.scale")] == ["model.layers.1.mlp.scale"]
    # A new receiver starts from scratch.
    assert {"model.layers.0.mlp.scale", "model.layers.1.mlp.scale"} <= set(
        _sent(owner, model, object())
    )


def _trainer():
    transfer = types.SimpleNamespace(
        _weight_update_info = {"names": [], "dtype_names": [], "shapes": [], "packed": True}
    )
    return types.SimpleNamespace(
        _lora_sync = False,
        accelerator = types.SimpleNamespace(state = None, device = None),
        is_fsdp_enabled = False,
        weight_transfer = transfer,
    )


@pytest.mark.parametrize("name", ["AsyncGRPOTrainer", "AsyncDistillationTrainer"])
def test_async_refit_carries_buffers_of_unrenamed_model(tmp_path, name):
    model = _lora(_llama(tmp_path))
    if R._unsloth_vllm_checkpoint_reverter(model) is not None:
        pytest.skip("this transformers renames Llama at load")
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    trainer = _trainer()
    rl._async_grpo_gguf_merged_sync(trainer, model, name)
    assert hasattr(
        trainer, "_streaming_iter"
    ), "persistent buffers were left to TRL's parameter walk"
    streamed = {n: t.detach().clone() for n, t in trainer._streaming_iter()}
    assert sorted(streamed) == sorted(expected)
    for key, tensor in expected.items():
        torch.testing.assert_close(streamed[key], tensor, rtol = 1e-5, atol = 1e-5)
    info = trainer.weight_transfer._weight_update_info
    assert info["names"] == list(streamed)


def test_async_refit_without_buffers_is_left_to_trl():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    trainer = _trainer()
    rl._async_grpo_gguf_merged_sync(trainer, transformers.LlamaForCausalLM(config))
    assert not hasattr(trainer, "_streaming_iter")
