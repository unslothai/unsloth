# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""AsyncGRPO / AsyncDistillation merged refits of a model transformers 5 renamed at load (Mixtral's experts):
the stream and the manifest the vLLM server sizes its buffers from carry the checkpoint's names and shapes."""

import copy
import os
import types

import pytest
import torch

import unsloth.models.rl as rl

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
safetensors_torch = pytest.importorskip("safetensors.torch")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_imports_this_tree():
    assert os.path.abspath(rl.__file__).startswith(_HERE), rl.__file__


def _saved(model, path):
    model.save_pretrained(path, safe_serialization = True)
    out = {}
    for file in sorted(os.listdir(path)):
        if file.endswith(".safetensors"):
            out.update(safetensors_torch.load_file(os.path.join(path, file)))
    return out


def _mixtral(tmp_path):
    config = transformers.MixtralConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
        num_local_experts = 4,
        num_experts_per_tok = 2,
    )
    torch.manual_seed(0)
    transformers.MixtralForCausalLM(config).save_pretrained(
        tmp_path / "init", safe_serialization = True
    )
    return transformers.MixtralForCausalLM.from_pretrained(
        tmp_path / "init", torch_dtype = torch.float32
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
def test_renamed_moe_refit_streams_checkpoint_names(tmp_path, name):
    model = _mixtral(tmp_path)
    if all("experts.0." not in k for k in _saved(model, tmp_path / "probe")):
        pytest.skip("this transformers saves Mixtral experts under their runtime names")
    lora = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False
    )
    torch.manual_seed(1)
    model = peft.get_peft_model(model, lora)
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    trainer = _trainer()
    rl._async_grpo_gguf_merged_sync(trainer, model, name)
    assert hasattr(
        trainer, "_streaming_iter"
    ), "dense renamed refit was left to TRL's runtime-name walk"
    streamed = {n: t.detach().clone() for n, t in trainer._streaming_iter()}
    assert sorted(streamed) == sorted(expected)
    for key, tensor in expected.items():
        torch.testing.assert_close(streamed[key].float(), tensor.float(), rtol = 1e-5, atol = 1e-5)
    info = trainer.weight_transfer._weight_update_info
    assert info["names"] == list(streamed) and info["packed"] is True
    assert info["shapes"] == [list(t.shape) for t in streamed.values()]


def test_dense_model_without_renames_is_left_to_trl(tmp_path):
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


def test_sharded_renamed_refit_is_left_to_trl(tmp_path):
    trainer = _trainer()
    trainer.is_fsdp_enabled = True
    rl._async_grpo_gguf_merged_sync(trainer, _mixtral(tmp_path))
    assert not hasattr(trainer, "_streaming_iter")
