# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM weight sync sends the checkpoint names vLLM loads, not transformers >= 5 runtime names.

transformers 5 renames Mixtral's block_sparse_moe to mlp and fuses its experts on load. vLLM's
Mixtral has no mlp module, so a sync under the runtime names fails at the first weight."""

import copy
import os

import pytest
import torch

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


def _reloaded(config_cls, model_cls, tmp_path, **kwargs):
    config = config_cls(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
        **kwargs,
    )
    torch.manual_seed(0)
    model_cls(config).save_pretrained(tmp_path / "init", safe_serialization = True)
    # from_pretrained, as in training: it records the conversions this checkpoint used.
    return model_cls.from_pretrained(tmp_path / "init", torch_dtype = torch.float32)


def _assert_same_state(streamed, expected):
    assert sorted(streamed) == sorted(expected)
    for name, tensor in expected.items():
        torch.testing.assert_close(streamed[name].float(), tensor.float(), rtol = 1e-5, atol = 1e-5)


def test_peft_merged_stream_matches_the_checkpoint_vllm_loads(tmp_path):
    model = _reloaded(
        transformers.MixtralConfig,
        transformers.MixtralForCausalLM,
        tmp_path,
        num_local_experts = 4,
        num_experts_per_tok = 2,
    )
    lora = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False
    )
    torch.manual_seed(1)
    model = peft.get_peft_model(model, lora)
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    streamed = {name: tensor for name, tensor, _ in R._unsloth_vllm_iter_peft_merged(model)}
    _assert_same_state(streamed, expected)


def test_trl_full_model_walk_matches_the_checkpoint_vllm_loads(tmp_path):
    # Full finetuning: TRL's own VLLMGeneration walk, behind Unsloth's _iter_named_params patch.
    model = _reloaded(
        transformers.MixtralConfig,
        transformers.MixtralForCausalLM,
        tmp_path,
        num_local_experts = 4,
        num_experts_per_tok = 2,
    )

    class Generation:
        def _iter_named_params(self):
            for name, param in self.model.named_parameters():
                yield name, param.data

    assert R._unsloth_vllm_patch_iter_named_params(Generation)
    generation = Generation()
    generation.model = model
    expected = _saved(model, tmp_path / "full")
    streamed = dict(generation._iter_named_params())
    _assert_same_state(streamed, expected)


def test_models_without_renamed_weights_stream_runtime_names(tmp_path):
    # Qwen3-MoE keeps its module names; vLLM loads its fused experts as they are, so nothing changes.
    model = _reloaded(
        transformers.Qwen3MoeConfig,
        transformers.Qwen3MoeForCausalLM,
        tmp_path,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 16,
        head_dim = 8,
    )
    lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], init_lora_weights = False)
    model = peft.get_peft_model(model, lora)
    runtime = [
        name.removeprefix("base_model.model.").replace(".base_layer", "")
        for name, _ in model.named_parameters()
        if "lora_" not in name
    ]
    streamed = [name for name, _, _ in R._unsloth_vllm_iter_peft_merged(model)]
    assert streamed == runtime
