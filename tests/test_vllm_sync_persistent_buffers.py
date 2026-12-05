# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# vLLM loads persistent buffers (DeepSeek-style e_score_correction_bias, Gemma 4 layer_scalar) as
# weights, and its layerwise reload rebuilds every layer tensor from what is sent. The merged stream
# must therefore carry them, exactly as the checkpoint vLLM was started from stores them.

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


def _assert_same_state(streamed, expected):
    assert sorted(streamed) == sorted(expected)
    for name, tensor in expected.items():
        torch.testing.assert_close(streamed[name].float(), tensor.float(), rtol = 1e-5, atol = 1e-5)


_TF5 = int(transformers.__version__.split(".")[0]) >= 5


def _assert_router_state(streamed, expected):
    # transformers 5 fuses DeepSeek experts at load and vLLM's own loader handles that layout,
    # so there only the buffers are compared; on 4.x the whole state must equal the checkpoint.
    if not _TF5:
        _assert_same_state(streamed, expected)
        return
    keys = [n for n in expected if n.endswith("e_score_correction_bias")]
    assert keys
    for name in keys:
        torch.testing.assert_close(streamed[name].float(), expected[name].float())


def _deepseek_v3(tmp_path):
    config = transformers.DeepseekV3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        moe_intermediate_size = 16,
        num_hidden_layers = 2,
        first_k_dense_replace = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        n_group = 1,
        topk_group = 1,
        kv_lora_rank = 16,
        q_lora_rank = 16,
        qk_rope_head_dim = 4,
        qk_nope_head_dim = 4,
        v_head_dim = 8,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.DeepseekV3ForCausalLM(config)
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.copy_(torch.randn_like(buffer))
    model.save_pretrained(tmp_path / "init", safe_serialization = True)
    return transformers.DeepseekV3ForCausalLM.from_pretrained(
        tmp_path / "init", torch_dtype = torch.float32
    )


def _lora(model, targets):
    torch.manual_seed(1)
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = targets, init_lora_weights = False)
    return peft.get_peft_model(model, config)


def test_merged_stream_carries_router_bias_buffers(tmp_path):
    model = _lora(_deepseek_v3(tmp_path), ["q_b_proj", "o_proj"])
    assert any(
        n.endswith("e_score_correction_bias")
        for n in _saved(model.base_model.model, tmp_path / "b")
    )
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    streamed = {name: tensor for name, tensor, _ in R._unsloth_vllm_iter_peft_merged(model)}
    _assert_router_state(streamed, expected)


def test_out_of_place_iter_named_params_carries_buffers(tmp_path):
    model = _lora(_deepseek_v3(tmp_path), ["q_b_proj"])

    class Generation:
        def _iter_named_params(self):
            raise AssertionError("the out-of-place path should not call TRL's walk")

    R._unsloth_vllm_patch_iter_named_params(Generation)
    generation = Generation()
    generation.model = model
    generation.accelerator = type(
        "A", (), {"state": type("S", (), {"fsdp_plugin": None, "deepspeed_plugin": None})()}
    )()
    assert R._unsloth_vllm_generation_merges_out_of_place(generation)
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    _assert_router_state(dict(generation._iter_named_params()), expected)


def test_non_persistent_buffers_are_not_sent(tmp_path):
    model = _lora(_deepseek_v3(tmp_path), ["q_b_proj"])
    streamed = [name for name, _, _ in R._unsloth_vllm_iter_peft_merged(model)]
    assert not any(name.endswith("inv_freq") for name in streamed)
    assert len(streamed) == len(set(streamed))


def test_buffer_values_follow_the_live_model(tmp_path):
    # Two refits: a buffer changed between them (e.g. aux-loss-free bias updates) reaches vLLM.
    model = _lora(_deepseek_v3(tmp_path), ["q_b_proj"])
    first = {n: t.clone() for n, t, _ in R._unsloth_vllm_iter_peft_merged(model)}
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.add_(1.0)
    second = {n: t.clone() for n, t, _ in R._unsloth_vllm_iter_peft_merged(model)}
    keys = [n for n in second if n.endswith("e_score_correction_bias")]
    assert keys
    for name in keys:
        torch.testing.assert_close(second[name], first[name] + 1.0)


def test_gemma4_layer_scalar_reaches_the_stream(tmp_path):
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("transformers without Gemma 4")
    config = transformers.Gemma4TextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        global_head_dim = 8,
        hidden_size_per_layer_input = 0,
        vocab_size_per_layer_input = 64,
        layer_types = ["sliding_attention", "full_attention"],
        sliding_window = 16,
        tie_word_embeddings = True,
    )
    torch.manual_seed(0)
    model = transformers.Gemma4ForCausalLM(config)
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            if name.endswith("layer_scalar"):
                buffer.fill_(0.37)
    model.save_pretrained(tmp_path / "init", safe_serialization = True)
    model = transformers.Gemma4ForCausalLM.from_pretrained(
        tmp_path / "init", torch_dtype = torch.float32
    )
    model = _lora(model, ["q_proj", "v_proj"])
    expected = _saved(copy.deepcopy(model).merge_and_unload(), tmp_path / "merged")
    assert any(n.endswith("layer_scalar") for n in expected)
    streamed = {name: tensor for name, tensor, _ in R._unsloth_vllm_iter_peft_merged(model)}
    for name in [n for n in streamed if n not in expected]:
        # Tied lm_head: the checkpoint drops it, vLLM ties it itself.
        assert name == "lm_head.weight", name
        streamed.pop(name)
    _assert_same_state(streamed, expected)
