# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA on a checkpoint saved in 8-bit (LLM.int8). Its layers keep int8 codes in `.weight` and the row scales beside
them, so Unsloth's fused LoRA kernels, which read `.weight`, have to leave them to their own forward."""

import copy

import pytest
import torch
import unsloth  # noqa: F401

bnb = pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from unsloth.kernels.utils import fast_linear_forward  # noqa: E402
from unsloth.models import llama as fast_llama  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _model():
    """A two layer Llama whose linears are LLM.int8 layers, with a LoRA whose B is not zero."""
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 97,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    model = transformers.LlamaForCausalLM(config).to(torch.float32)
    for module in list(model.model.modules()):
        for name, child in list(module.named_children()):
            if type(child) is torch.nn.Linear:
                layer = bnb.nn.Linear8bitLt(
                    child.in_features, child.out_features, bias = False, has_fp16_weights = False
                )
                layer.weight = bnb.nn.Int8Params(
                    child.weight.data, requires_grad = False, has_fp16_weights = False
                )
                setattr(module, name, layer.to("cpu"))
    model.is_loaded_in_8bit = True
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS, task_type = "CAUSAL_LM"),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std = 0.02)
    return model


def _patch(monkeypatch, model):
    """What FastLanguageModel.get_peft_model does last."""
    from transformers.trainer import Trainer

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError("not called")

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model.max_seq_length = model.base_model.model.max_seq_length = 64
    fast_llama.FastLlamaModel.patch_peft_model(model, use_gradient_checkpointing = False)


def _step(model):
    ids = torch.arange(1, 33).reshape(2, 16)
    model.zero_grad()
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    return loss.detach(), {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }


@pytest.fixture(scope = "module")
def int8_on_cpu():
    layer = bnb.nn.Linear8bitLt(8, 8, bias = False, has_fp16_weights = False)
    layer.weight = bnb.nn.Int8Params(torch.randn(8, 8), requires_grad = False)
    try:
        layer = layer.to("cpu")
        layer(torch.randn(1, 8))
    except Exception as error:
        pytest.skip(f"this bitsandbytes has no 8-bit on a CPU: {error}")
    if layer.weight.dtype != torch.int8:
        pytest.skip("this bitsandbytes quantizes to 8-bit on a GPU only")


def test_training_keeps_the_layers_own_forward(int8_on_cpu, monkeypatch):
    model = _model()
    want_loss, want = _step(model)
    _patch(monkeypatch, model)
    assert not fast_llama._fused_lora_modules(model)
    loss, grads = _step(model)
    assert torch.equal(loss, want_loss)
    assert grads.keys() == want.keys() and len(grads) > 0
    for name, grad in grads.items():
        torch.testing.assert_close(grad, want[name])


def test_a_16bit_base_still_gets_the_fused_kernels(int8_on_cpu, monkeypatch):
    config = _model().config
    model = peft.get_peft_model(
        transformers.LlamaForCausalLM(copy.deepcopy(config)),
        peft.LoraConfig(r = 4, target_modules = TARGETS, task_type = "CAUSAL_LM"),
    )
    _patch(monkeypatch, model)
    assert len(fast_llama._fused_lora_modules(model)) == 4


@pytest.mark.parametrize("rows, tokens", [(1, 1), (3, 1), (1, 5)])
def test_decode_uses_the_layers_own_forward(int8_on_cpu, rows, tokens):
    proj = _model().base_model.model.model.layers[0].self_attn.q_proj
    x = torch.randn(rows, tokens, 64)
    with torch.no_grad():
        torch.testing.assert_close(fast_linear_forward(proj, x), proj(x))
