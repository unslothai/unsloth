# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM weight sync of packed GGUF models: expert stacks (GgufExpertParam) reach vLLM as the dense
stack a densified model holds, never as their uint8 blocks; evicted (offload_layers) or expert
parallel stacks are refused; frozen packed layers are skipped before they are decoded."""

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
from tests.test_vllm_sync_gguf_packed_base import _Client, _models, _stream

# The arm under test is the tree pytest runs from (its own copy of unsloth and tests/).
_HERE = os.path.abspath(os.getcwd())
_Q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
_E, _N, _K = 3, 8, 64


def test_imports_this_tree():
    import unsloth
    assert os.path.abspath(unsloth.__file__).startswith(_HERE), unsloth.__file__
    assert os.path.abspath(R.__file__).startswith(_HERE), R.__file__


def _expert_class():
    cls = gp.gguf_expert_param_class()
    if cls is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    return cls


def _expert_blocks(seed):
    elems, size = ref.GGML_BLOCK[_Q8_0]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (_E * _N * _K // elems, size), dtype = np.uint8)
    raw[:, 0:2] = np.array([0.002], dtype = np.float16).view(np.uint8)
    return torch.from_numpy(raw.reshape(_E, _N, ref.row_bytes(_Q8_0, _K)).copy())


def _reference(blocks, scales, transposed):
    """Independent of GgufExpertParam: the reference GGUF decode, scaled in float32, rounded once."""
    dense = ref.dequantize_gguf(blocks.reshape(_E * _N, -1), _Q8_0, (_E * _N, _K), torch.float32)
    dense = dense.reshape(_E, _N, _K)
    if scales is not None:
        dense = dense * scales.view(-1, 1, 1)
    dense = dense.to(torch.bfloat16)
    return dense.transpose(-2, -1).contiguous() if transposed else dense


def _add_experts(packed, dense):
    """One plain and one transposed, per-expert-scaled GGUF stack, beside their dense twins."""
    cls = _expert_class()
    scales = torch.tensor([1.0, 2.0, 0.5])
    for model, is_packed in ((packed, True), (dense, False)):
        experts = nn.Module()
        for seed, (name, transposed, scale) in enumerate(
            (("gate_up_proj", False, None), ("down_proj", True, scales))
        ):
            blocks = _expert_blocks(100 + seed)
            if is_packed:
                param = cls(
                    blocks,
                    ggml_type = _Q8_0,
                    packed_cols = _K,
                    packed_transposed = transposed,
                    packed_scales = scale,
                )
            else:
                param = nn.Parameter(_reference(blocks, scale, transposed), requires_grad = False)
            experts.register_parameter(name, param)
        model.base_model.model.model.layers[0].mlp.add_module("experts", experts)
    return packed, dense


def _expert_models():
    return _add_experts(*_models())


def _assert_dense_stream(got, want):
    assert [n for n, _ in got] == [n for n, _ in want]
    for (name, a), (_, b) in zip(got, want):
        assert a.dtype != torch.uint8, name
        assert a.dtype == b.dtype and a.shape == b.shape, (name, a.dtype, a.shape, b.dtype, b.shape)
        torch.testing.assert_close(a, b, rtol = 0, atol = 1e-6, msg = name)


def _async_trainer():
    transfer = types.SimpleNamespace(
        _weight_update_info = {"names": [], "dtype_names": [], "shapes": [], "packed": True}
    )
    return types.SimpleNamespace(
        _lora_sync = False,
        weight_transfer = transfer,
        accelerator = types.SimpleNamespace(state = types.SimpleNamespace(deepspeed_plugin = None)),
        is_fsdp_enabled = False,
    )


# ---------------------------------------------------------------------------------------------
# S20-B-2: GGUF expert stacks in the AsyncGRPO sender and the merged-weight iterator
# ---------------------------------------------------------------------------------------------


def test_expert_stack_reference_matches_the_packed_decode():
    packed, dense = _expert_models()
    got = dict(packed.base_model.model.model.layers[0].mlp.experts.named_parameters())
    want = dict(dense.base_model.model.model.layers[0].mlp.experts.named_parameters())
    for name in want:
        assert torch.equal(got[name].dequantize(), want[name]), name


def test_iterator_streams_expert_stacks_dequantized():
    packed, dense = _expert_models()
    got, want = _stream(packed), _stream(dense)
    names = [n for n, _ in got]
    assert "model.layers.0.mlp.experts.down_proj" in names
    _assert_dense_stream(got, want)


def test_async_grpo_manifest_and_stream_carry_dense_expert_stacks():
    packed, dense = _expert_models()
    trainer = _async_trainer()
    rl._async_grpo_gguf_merged_sync(trainer, packed)
    want = _stream(dense)
    _assert_dense_stream(list(trainer._streaming_iter()), want)
    info = trainer.weight_transfer._weight_update_info
    assert info["names"] == [n for n, _ in want]
    assert info["shapes"] == [list(t.shape) for _, t in want]
    assert info["dtype_names"] == [str(t.dtype).split(".")[-1] for _, t in want]
    assert "uint8" not in info["dtype_names"]


def test_async_grpo_takes_over_a_model_whose_only_gguf_blocks_are_experts():
    # Dense attention / MLP linears, packed experts: TRL's own walk would send the uint8 blocks.
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    models = []
    for _ in range(2):
        torch.manual_seed(0)
        model = transformers.LlamaForCausalLM(config)
        lora = peft.LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = False)
        torch.manual_seed(1)
        models.append(peft.get_peft_model(model, lora))
    packed, dense = _add_experts(*models)
    trainer = _async_trainer()
    rl._async_grpo_gguf_merged_sync(trainer, packed)
    assert getattr(trainer, "_unsloth_gguf_merged_sync", False)
    _assert_dense_stream(list(trainer._streaming_iter()), _stream(dense))


def _evict(param):
    param.data = torch.empty((0,), dtype = torch.uint8)


def test_async_grpo_refuses_block_swapped_gguf_layers():
    packed, _ = _expert_models()
    layers = packed.base_model.model.model.layers
    layers._unsloth_block_swap = object()
    _evict(layers[0].mlp.experts.down_proj)
    with pytest.raises(RuntimeError, match = "offload"):
        rl._async_grpo_gguf_merged_sync(_async_trainer(), packed)


def test_iterator_refuses_evicted_expert_stacks():
    packed, _ = _expert_models()
    _evict(packed.base_model.model.model.layers[0].mlp.experts.down_proj)
    with pytest.raises(RuntimeError, match = "GGUF"):
        _stream(packed)


def test_iterator_refuses_expert_parallel_shards():
    packed, _ = _expert_models()
    stack = packed.base_model.model.model.layers[0].mlp.experts.gate_up_proj
    stack._unsloth_ep = ("4bit", 2, 2)
    with pytest.raises(RuntimeError, match = "expert parallel"):
        _stream(packed)


def test_ordinary_sync_still_refuses_gguf_experts():
    packed, _ = _expert_models()
    assert R._unsloth_vllm_quantized(packed)


# ---------------------------------------------------------------------------------------------
# D-5 / E-15: no GGUF decode just to find adapted layers, none for frozen layers already sent
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def decodes(monkeypatch):
    calls = []
    original = gp.UnslothGGUFLinear.dequantize_weight

    def counted(self, dtype = None):
        calls.append(self)
        return original(self, dtype)

    monkeypatch.setattr(gp.UnslothGGUFLinear, "dequantize_weight", counted)
    return calls


def _adapted_bases(model):
    return [
        m.base_layer
        for m in R._unsloth_vllm_lora_layers(model)
        if isinstance(m.base_layer, gp.UnslothGGUFLinear)
    ]


def _server_trainer(model):
    return types.SimpleNamespace(
        model = model,
        vllm_mode = "server",
        vllm_client = _Client(),
        accelerator = types.SimpleNamespace(
            is_main_process = True, state = types.SimpleNamespace(deepspeed_plugin = None)
        ),
        is_fsdp_enabled = False,
    )


def test_adapted_layer_discovery_does_not_decode(decodes, monkeypatch):
    packed, _ = _models(target_modules = ("q_proj", "v_proj"))
    monkeypatch.setattr(R, "_unsloth_vllm_iter_peft_merged", lambda *a, **k: iter(()))
    decodes.clear()  # PEFT reads `weight` while it wraps the layers
    R._unsloth_vllm_sync_peft_merged(_server_trainer(packed))
    assert len(decodes) == 0


def test_frozen_packed_layers_are_skipped_before_decoding(decodes):
    packed, dense = _models(target_modules = ("q_proj", "v_proj"))
    trainer = _server_trainer(packed)
    adapted = _adapted_bases(packed)
    n_packed = sum(isinstance(m, gp.UnslothGGUFLinear) for m in packed.modules())
    assert len(adapted) == 4 and n_packed == 14
    decodes.clear()  # PEFT reads `weight` while it wraps the layers
    R._unsloth_vllm_sync_peft_merged(trainer)
    assert len(decodes) == n_packed
    first = dict(trainer.vllm_client.sent)
    assert first.keys() == dict(_stream(dense)).keys()
    decodes.clear()
    trainer.vllm_client.sent.clear()
    R._unsloth_vllm_sync_peft_merged(trainer)
    assert sorted(map(id, decodes)) == sorted(map(id, adapted))
    assert sorted(n for n, _ in trainer.vllm_client.sent) == sorted(
        f"model.layers.{i}.self_attn.{p}.weight" for i in range(2) for p in ("q_proj", "v_proj")
    )
    state = trainer.__dict__["_unsloth_vllm_frozen_sync"]
    assert state["skipped"] > 0
    # The receiver still ends the sync holding the full stream.
    full = dict(_stream(packed))
    first.update(trainer.vllm_client.sent)
    assert first.keys() == full.keys()
    for name in full:
        assert torch.equal(first[name], full[name]), name


def _trl_generation(model, engine):
    class Generation:
        def _iter_named_params(self):
            for name, param in self.model.named_parameters():
                yield name.removeprefix("base_model.model.").replace(".base_layer", ""), param

    R._unsloth_vllm_patch_iter_named_params(Generation)
    generation = Generation()
    generation.model = model
    generation.llm = types.SimpleNamespace(reset_prefix_cache = lambda: None)
    generation.accelerator = types.SimpleNamespace(
        state = types.SimpleNamespace(fsdp_plugin = None, deepspeed_plugin = None)
    )
    generation._dist = types.SimpleNamespace(is_fsdp = False)
    return generation


class _Engine:
    def __init__(self):
        self.loaded = []
        self.state = {}

    def load_weights(self, weights):
        for name, tensor in weights:
            self.loaded.append(name)
            self.state[name] = tensor.detach().clone()


@pytest.mark.parametrize("bucket_mb", ["1024", "0"])
def test_trl_colocate_sync_skips_frozen_packed_layers(decodes, bucket_mb, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_WEIGHT_SYNC_BUCKET_MB", bucket_mb)
    packed, _ = _models(target_modules = ("q_proj", "v_proj"))
    engine = _Engine()
    generation = _trl_generation(packed, engine)
    adapted = _adapted_bases(packed)
    R._unsloth_vllm_sync_colocate(generation, engine)
    full = dict(_stream(packed))
    assert sorted(engine.loaded) == sorted(full)
    with torch.no_grad():
        for name, param in packed.named_parameters():
            if "lora_B" in name:
                param.add_(0.01)
    decodes.clear()
    engine.loaded.clear()
    R._unsloth_vllm_sync_colocate(generation, engine)
    assert sorted(map(id, decodes)) == sorted(map(id, adapted))
    assert sorted(engine.loaded) == sorted(
        f"model.layers.{i}.self_attn.{p}.weight" for i in range(2) for p in ("q_proj", "v_proj")
    )
    full = dict(_stream(packed))
    assert engine.state.keys() == full.keys()
    for name in full:
        assert torch.equal(engine.state[name], full[name]), name


def test_frozen_expert_stacks_are_skipped_before_decoding(monkeypatch):
    packed, dense = _expert_models()
    cls = _expert_class()
    calls = []
    original = cls.dequantize_experts

    def counted(self, *args, **kwargs):
        calls.append(id(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "dequantize_experts", counted)
    trainer = _server_trainer(packed)
    R._unsloth_vllm_sync_peft_merged(trainer)
    assert len(set(calls)) == 2
    first = dict(trainer.vllm_client.sent)
    want = dict(_stream(dense))
    for name in ("gate_up_proj", "down_proj"):
        key = f"model.layers.0.mlp.experts.{name}"
        assert torch.equal(first[key], want[key]), key
    calls.clear()
    trainer.vllm_client.sent.clear()
    R._unsloth_vllm_sync_peft_merged(trainer)
    assert calls == []
    assert not any(".experts." in n for n, _ in trainer.vllm_client.sent)
