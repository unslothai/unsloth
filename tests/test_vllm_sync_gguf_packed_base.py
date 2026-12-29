# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import types

import numpy as np
import pytest
import torch
from torch import nn

import unsloth.models.rl as rl
import unsloth.models.rl_replacements as R
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_Q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
_PACKED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def test_imports_this_tree():
    assert os.path.abspath(R.__file__).startswith(_HERE), R.__file__


def _q8_0_blocks(rows, cols, seed):
    elems, size = ref.GGML_BLOCK[_Q8_0]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    raw[:, 0:2] = np.array([0.002], dtype = np.float16).view(np.uint8)
    return torch.from_numpy(raw.reshape(rows, ref.row_bytes(_Q8_0, cols)).copy())


def _models(target_modules = ("q_proj", "v_proj", "down_proj"), peft_kwargs = None):
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    packed_model = transformers.LlamaForCausalLM(config)
    torch.manual_seed(0)
    dense_model = transformers.LlamaForCausalLM(config)
    seed = 0
    for (name, module), dense in zip(packed_model.named_modules(), dense_model.modules()):
        for child in _PACKED:
            linear = getattr(module, child, None)
            if not isinstance(linear, nn.Linear):
                continue
            seed += 1
            rows, cols = linear.out_features, linear.in_features
            blocks = _q8_0_blocks(rows, cols, seed)
            setattr(
                module,
                child,
                gp.UnslothGGUFLinear.from_packed(
                    blocks, _Q8_0, cols, rows, compute_dtype = torch.float32
                ),
            )
            weight = ref.dequantize_gguf(blocks, _Q8_0, (rows, cols), torch.float32)
            getattr(dense, child).weight = nn.Parameter(weight, requires_grad = False)
    out = []
    for model in (packed_model, dense_model):
        lora = peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = list(target_modules),
            init_lora_weights = False,
            **(peft_kwargs or {}),
        )
        torch.manual_seed(1)
        out.append(peft.get_peft_model(model, lora))
    return out


def _step(model, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.add_(torch.randn(param.shape, generator = generator) * 0.05)


def _stream(model):
    return [(name, tensor) for name, tensor, _ in R._unsloth_vllm_iter_peft_merged(model)]


def _assert_same_stream(got, want):
    assert [n for n, _ in got] == [n for n, _ in want]
    for (name, a), (_, b) in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape, name
        torch.testing.assert_close(a, b, rtol = 0, atol = 1e-6, msg = name)


def test_merged_stream_is_the_dense_twins():
    packed, dense = _models()
    for step in range(2):
        got, want = _stream(packed), _stream(dense)
        assert not any(name.endswith("weight_packed") for name, _ in got)
        assert all(t.dtype != torch.uint8 for _, t in got)
        _assert_same_stream(got, want)
        _step(packed, step)
        _step(dense, step)
    q = "model.layers.0.self_attn.q_proj.weight"
    before = dict(_stream(packed))[q].clone()
    _step(packed, 7)
    assert not torch.equal(dict(_stream(packed))[q], before)


def test_frozen_packed_layers_without_lora_are_dequantized_too():
    packed, dense = _models(target_modules = ("q_proj",))
    _assert_same_stream(_stream(packed), _stream(dense))


def test_trl_vllm_generation_sync_streams_dequantized_merged():
    packed, dense = _models()

    class Generation:
        def __init__(self, model):
            self.model = model
            self.accelerator = types.SimpleNamespace(
                is_main_process = True,
                state = types.SimpleNamespace(fsdp_plugin = None, deepspeed_plugin = None),
            )
            self._dist = types.SimpleNamespace(is_fsdp = False)

        def _iter_named_params(self):
            for name, param in self.model.named_parameters():
                yield name.removeprefix("base_model.model.").replace(".base_layer", ""), param

    assert R._unsloth_vllm_patch_iter_named_params(Generation)
    assert not R._unsloth_vllm_quantized(packed)
    got = list(Generation(packed)._iter_named_params())
    _assert_same_stream(got, _stream(dense))


class _Client:
    def __init__(self):
        self.sent = []

    def update_named_param(self, name, tensor):
        self.sent.append((name, tensor.detach().clone()))

    def reset_prefix_cache(self):
        pass


def test_move_model_to_vllm_server_sync_streams_dequantized_merged():
    packed, dense = _models()
    trainers = []
    for model in (packed, dense):
        trainer = types.SimpleNamespace(
            model = model,
            vllm_mode = "server",
            vllm_client = _Client(),
            accelerator = types.SimpleNamespace(
                is_main_process = True,
                state = types.SimpleNamespace(deepspeed_plugin = None),
            ),
            is_fsdp_enabled = False,
        )
        assert R._unsloth_vllm_sync_kind(trainer) == "peft_merged"
        trainers.append(trainer)
    for step in range(2):
        for trainer in trainers:
            trainer.vllm_client.sent.clear()
            R._unsloth_vllm_sync_peft_merged(trainer)
        _assert_same_stream(trainers[0].vllm_client.sent, trainers[1].vllm_client.sent)
        assert not any(n.endswith("weight_packed") for n, _ in trainers[0].vllm_client.sent)
        _step(packed, step)
        _step(dense, step)


def test_async_grpo_merged_sync_streams_and_manifests_dequantized():
    packed, dense = _models()
    trl_manifest = {
        "names": [n for n, _ in packed.named_parameters()],
        "dtype_names": ["uint8"],
        "shapes": [[1]],
        "packed": True,
    }
    transfer = types.SimpleNamespace(_weight_update_info = dict(trl_manifest))
    trainer = types.SimpleNamespace(
        _lora_sync = False,
        weight_transfer = transfer,
        accelerator = types.SimpleNamespace(state = types.SimpleNamespace(deepspeed_plugin = None)),
        is_fsdp_enabled = False,
    )
    rl._async_grpo_gguf_merged_sync(trainer, packed)
    want = _stream(dense)
    _assert_same_stream(list(trainer._streaming_iter()), want)
    info = transfer._weight_update_info
    assert info["names"] == [n for n, _ in want] and info["packed"] is True
    assert info["shapes"] == [list(t.shape) for _, t in want]
    assert set(info["dtype_names"]) == {"float32"}


def test_async_grpo_adapter_sync_is_left_alone():
    packed, _ = _models()
    trainer = types.SimpleNamespace(_lora_sync = True)
    rl._async_grpo_gguf_merged_sync(trainer, packed)
    assert not hasattr(trainer, "_streaming_iter")


def test_unsupported_packed_setups_are_refused():
    packed, _ = _models(peft_kwargs = {"use_dora": True})
    problems = R._unsloth_vllm_peft_unsupported(packed)
    assert any("GGUF" in p for p in problems), problems
    with pytest.raises(RuntimeError, match = "GGUF"):
        _stream(packed)
    packed, _ = _models()
    trainer = types.SimpleNamespace(
        model = packed,
        accelerator = types.SimpleNamespace(
            state = types.SimpleNamespace(deepspeed_plugin = types.SimpleNamespace(zero_stage = 3))
        ),
        is_fsdp_enabled = False,
    )
    with pytest.raises(RuntimeError, match = "GGUF"):
        R._unsloth_vllm_sync_kind(trainer)


def test_packed_blocks_the_sync_cannot_dequantize_count_as_quantized():
    model = nn.Sequential(nn.Linear(4, 4))
    assert not R._unsloth_vllm_quantized(model)
    other = nn.Module()
    other.weight_packed = nn.Parameter(torch.zeros(4, 2, dtype = torch.uint8), requires_grad = False)
    model.add_module("mxfp4", other)
    assert R._unsloth_vllm_quantized(model)
    stack = nn.Sequential(nn.Linear(4, 4))
    param = nn.Parameter(torch.zeros(2, 4, 2, dtype = torch.uint8), requires_grad = False)
    param.packed_format = "gguf"
    stack[0].experts = param
    assert R._unsloth_vllm_quantized(stack)


def test_packed_gguf_load_marker_is_not_quantized():
    # transformers' GGUF quantizer leaves quantization_method = "gguf" after Unsloth drops it.
    packed, _ = _models()
    packed.base_model.model.quantization_method = "gguf"
    assert not R._unsloth_vllm_quantized(packed)
    assert R._unsloth_vllm_sync_unsafe(packed)
    dense = nn.Sequential(nn.Linear(4, 4))
    dense.quantization_method = "gguf"
    assert R._unsloth_vllm_quantized(dense)


def test_async_grpo_merged_sync_moves_tensors_to_the_accelerator():
    packed, _ = _models()
    device = torch.device("meta")
    trainer = types.SimpleNamespace(
        _lora_sync = False,
        weight_transfer = None,
        accelerator = types.SimpleNamespace(state = None, device = device),
        is_fsdp_enabled = False,
    )
    rl._async_grpo_gguf_merged_sync(trainer, packed)
    assert all(t.device == device for _, t in trainer._streaming_iter())
