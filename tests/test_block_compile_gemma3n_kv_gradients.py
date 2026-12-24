# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 3n's shared K/V under reentrant checkpointing: block compiled gradients equal the plain model's in every step."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import _block_compile as bc

modeling = pytest.importorskip("transformers.models.gemma3n.modeling_gemma3n")


def _model():
    from transformers.models.gemma3n.configuration_gemma3n import Gemma3nTextConfig

    config = Gemma3nTextConfig(
        vocab_size = 64,
        vocab_size_per_layer_input = 64,
        hidden_size = 32,
        hidden_size_per_layer_input = 8,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers = 2,
        activation_sparsity_pattern = [0.0] * 4,
        laurel_rank = 4,
        sliding_window = 8,
        pad_token_id = 0,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return modeling.Gemma3nForCausalLM(config).float().train()


def _gradients(model, ids):
    model.zero_grad(set_to_none = True)
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_shared_kv_gradients_stay_right_when_a_step_reuses_graphs(monkeypatch):
    # The second step runs graphs of the first. One traced before a reader left a gradient dropped the K/V gradients of
    # the later layers: relative error 0.29, same loss.
    zoo_gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    zoo = pytest.importorskip("unsloth_zoo.temporary_patches.gemma3n")
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    zoo.patch_Gemma3nTextAttention_kv_sharing()
    layer_class = modeling.Gemma3nTextDecoderLayer
    monkeypatch.setattr(layer_class, "forward", layer_class.forward)
    batches = [torch.randint(1, 64, (2, length)) for length in (9, 9, 12, 9)]
    model = _model()
    expected = [_gradients(model, ids) for ids in batches]

    real_compile, compiled = torch.compile, []

    def backend(gm, inputs):
        compiled.append(gm)
        return gm

    def compile(fn, **kwargs):
        kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
        return real_compile(fn, backend = backend, **kept)

    monkeypatch.setattr(torch, "compile", compile)
    torch._dynamo.reset()
    try:
        bc._wrap(layer_class, {})
        for layer in model.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = zoo_gc.unsloth_gradient_checkpoint
        model.enable_input_require_grads()
        for step, ids in enumerate(batches):
            found = _gradients(model, ids)
            assert found.keys() == expected[step].keys()
            for name, grad in expected[step].items():
                torch.testing.assert_close(
                    found[name], grad, rtol = 1e-3, atol = 1e-5, msg = f"step {step} {name}"
                )
    finally:
        torch._dynamo.reset()
    assert compiled
    # transformers <= 5.5 shares K/V through a cache stand-in Dynamo cannot trace: those layers fall back to eager.
    if zoo._GEMMA3N_ATTENTION_FORWARD["mode"] != "cache":
        assert all(layer._unsloth_block_mode != bc._OFF for layer in model.model.layers)
