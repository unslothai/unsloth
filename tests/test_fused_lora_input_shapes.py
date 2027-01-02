# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fused LoRA QKV / O on non-contiguous and 2D inputs, and inputs shared with a sibling branch (#21869)."""

from __future__ import annotations

import os
import sys

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora
from unsloth.kernels import utils as kernel_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fused_lora_dropout_bias import H, _peft_block  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402  tests/_shared, on sys.path via tests/conftest.py

DTYPE = torch.float64


def _qkv_fused(block):
    return lambda X: fast_lora.apply_lora_qkv(block, X)


def _qkv_peft(block):
    return lambda X: (block.q_proj(X), block.k_proj(X), block.v_proj(X))


def _o_fused(block):
    return lambda X: (fast_lora.apply_lora_o(block, X),)


def _o_peft(block):
    return lambda X: (block.o_proj(X),)


PATHS = {"qkv": (_qkv_fused, _qkv_peft), "o": (_o_fused, _o_peft)}


def _inputs(kind):
    torch.manual_seed(0)
    if kind == "2d":
        return torch.randn(12, H, dtype = DTYPE), lambda x: x
    if kind == "sliced":
        return torch.randn(2, 6, H, dtype = DTYPE), lambda x: x[:, 1:4, :]
    if kind == "transposed":
        return torch.randn(5, 2, H, dtype = DTYPE), lambda x: x.transpose(0, 1)
    return torch.randn(2, 3, H, dtype = DTYPE), lambda x: x


def _grads(
    model,
    fn,
    x0,
    select,
    seed = 1,
):
    """Seeded backprop through fn(select(x0 * 1)); the *1 makes a non-leaf input, as in a decoder layer."""
    model.zero_grad(set_to_none = True)
    x = x0.clone().requires_grad_()
    outputs = fn(select(x * 1))
    generator = torch.Generator().manual_seed(seed)
    loss = sum((y * torch.randn(y.shape, generator = generator, dtype = DTYPE)).sum() for y in outputs)
    loss.backward()
    lora = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return [y.detach() for y in outputs], x.grad, lora


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("kind", ["contiguous", "2d", "sliced", "transposed"])
@pytest.mark.parametrize("inplace", [True, False])
def test_fused_matches_peft_for_input_layout(path, kind, inplace):
    if path == "o" and not inplace:
        pytest.skip(reason = "apply_lora_o has no inplace option")
    model, block = _peft_block("cpu", DTYPE, 0.0)
    fused, peft = PATHS[path]
    x0, select = _inputs(kind)

    fused_fn = fused(block)
    if path == "qkv":
        fused_fn = lambda X: fast_lora.apply_lora_qkv(block, X, inplace = inplace)  # noqa: E731
    spy = []
    original = fast_lora.LoRA_QKV.apply if path == "qkv" else fast_lora.LoRA_W.apply
    kernel = fast_lora.LoRA_QKV if path == "qkv" else fast_lora.LoRA_W

    def counting_apply(*args):
        spy.append(args[0].shape)
        return original(*args)

    kernel.apply = counting_apply
    try:
        got = _grads(model, fused_fn, x0, select)
    finally:
        kernel.apply = original
    assert spy, "the fused kernel did not run"
    want = _grads(model, peft(block), x0, select)

    for y, ref in zip(got[0], want[0]):
        assert y.shape == ref.shape
        torch.testing.assert_close(y, ref)
    assert got[1].shape == x0.shape
    torch.testing.assert_close(got[1], want[1])
    assert got[2].keys() == want[2].keys() and got[2]
    for name in want[2]:
        torch.testing.assert_close(got[2][name], want[2][name], msg = name)


class _SiblingBranch(torch.nn.Module):
    """Stands in for FalconH1's Mamba mixer: runs before attention and saves X for its backward."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.weight = torch.nn.Parameter(torch.randn(H, H, dtype = DTYPE) * 0.1)

    def forward(self, X):
        return torch.tanh(X @ self.weight)


def _parallel_block(block, sibling, qkv):
    def run(hidden_states):
        side = sibling(hidden_states)
        Q, K, V = qkv(hidden_states)
        return side, Q, K, V

    return run


@pytest.mark.parametrize("kind", ["contiguous", "2d", "sliced", "transposed"])
def test_shared_qkv_input_is_left_for_the_sibling_branch(kind):
    model, block = _peft_block("cpu", DTYPE, 0.0)
    sibling = _SiblingBranch()
    x0, select = _inputs(kind)

    block.__dict__[fast_lora._QKV_INPUT_SHARED] = True
    try:
        got = _grads(model, _parallel_block(block, sibling, _qkv_fused(block)), x0, select)
        sibling_grad = sibling.weight.grad.clone()
        sibling.weight.grad = None
    finally:
        del block.__dict__[fast_lora._QKV_INPUT_SHARED]
    want = _grads(model, _parallel_block(block, sibling, _qkv_peft(block)), x0, select)

    torch.testing.assert_close(got[1], want[1])
    torch.testing.assert_close(sibling_grad, sibling.weight.grad)
    for name in want[2]:
        torch.testing.assert_close(got[2][name], want[2][name], msg = name)


def test_unshared_qkv_input_still_takes_the_inplace_path():
    model, block = _peft_block("cpu", DTYPE, 0.0)
    x0, select = _inputs("contiguous")
    with pytest.raises(RuntimeError, match = "inplace operation"):
        _grads(model, _parallel_block(block, _SiblingBranch(), _qkv_fused(block)), x0, select)


def test_qkv_before_its_sibling_stays_in_place():
    model, block = _peft_block("cpu", DTYPE, 0.0)
    sibling = _SiblingBranch()
    x0, select = _inputs("contiguous")
    seen = []

    def qkv_then_sibling(fused):
        def run(hidden_states):
            seen.append((hidden_states, hidden_states._version))
            Q, K, V = (
                fast_lora.apply_lora_qkv(block, hidden_states)
                if fused
                else (
                    block.q_proj(hidden_states),
                    block.k_proj(hidden_states),
                    block.v_proj(hidden_states),
                )
            )
            return sibling(hidden_states), Q, K, V

        return run

    got = _grads(model, qkv_then_sibling(True), x0, select)
    sibling_grad = sibling.weight.grad.clone()
    sibling.weight.grad = None
    hidden_states, version = seen[0]
    assert hidden_states._version > version, "LoRA_QKV did not write dX in place"
    want = _grads(model, qkv_then_sibling(False), x0, select)

    torch.testing.assert_close(got[1], want[1])
    torch.testing.assert_close(sibling_grad, sibling.weight.grad)
    for name in want[2]:
        torch.testing.assert_close(got[2][name], want[2][name], msg = name)


@pytest.mark.skipif(not has_real_cuda(), reason = "the fused MLP runs Triton kernels")
@pytest.mark.parametrize("kind", ["contiguous", "2d", "sliced", "transposed"])
@pytest.mark.parametrize("inplace", [True, False])
def test_fused_mlp_matches_peft_for_input_layout_cuda(kind, inplace):
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, block = _peft_block("cuda", dtype, 0.0)
    x0, select = _inputs(kind)
    x0 = x0.to("cuda", dtype)
    calls = []
    original = fast_lora.LoRA_MLP.apply

    def counting_apply(*args):
        calls.append(args[0].shape)
        return original(*args)

    def run(fn):
        model.zero_grad(set_to_none = True)
        x = x0.clone().requires_grad_()
        y = fn(select(x * 1))
        generator = torch.Generator(device = "cuda").manual_seed(1)
        (y.float() * torch.randn(y.shape, generator = generator, device = "cuda")).sum().backward()
        lora = {n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None}
        return y.detach().float(), x.grad, lora

    fast_lora.LoRA_MLP.apply = counting_apply
    try:
        got = run(lambda X: fast_lora.apply_lora_mlp_swiglu(block, X, inplace = inplace))
    finally:
        fast_lora.LoRA_MLP.apply = original
    assert calls, "the fused kernel did not run"
    want = run(lambda X: block.down_proj(block.act_fn(block.gate_proj(X)) * block.up_proj(X)))

    tol = dict(rtol = 5e-2, atol = 5e-2)
    torch.testing.assert_close(got[0], want[0], **tol)
    assert got[1].shape == x0.shape
    torch.testing.assert_close(got[1].float(), want[1].float(), **tol)
    assert got[2].keys() == want[2].keys() and got[2]
    for name in want[2]:
        scale = max(1.0, want[2][name].abs().max().item())
        torch.testing.assert_close(
            got[2][name], want[2][name], rtol = 5e-2, atol = 5e-2 * scale, msg = name
        )


@pytest.mark.parametrize("kind", ["sliced", "transposed"])
def test_unflagged_strided_shared_input_is_not_overwritten(kind):
    # A strided X is reshaped into a copy, so the in-place dX never reaches the caller's tensor.
    model, block = _peft_block("cpu", DTYPE, 0.0)
    sibling = _SiblingBranch()
    x0, select = _inputs(kind)
    got = _grads(model, _parallel_block(block, sibling, _qkv_fused(block)), x0, select)
    sibling_grad = sibling.weight.grad.clone()
    sibling.weight.grad = None
    want = _grads(model, _parallel_block(block, sibling, _qkv_peft(block)), x0, select)

    torch.testing.assert_close(got[1], want[1])
    torch.testing.assert_close(sibling_grad, sibling.weight.grad)
    for name in want[2]:
        torch.testing.assert_close(got[2][name], want[2][name], msg = name)


def test_shared_flag_keeps_apply_qkv_identity():
    model, block = _peft_block("cpu", DTYPE, 0.0)
    block.apply_qkv = fast_lora.apply_lora_qkv
    block.__dict__[fast_lora._QKV_INPUT_SHARED] = True
    assert block.apply_qkv is fast_lora.apply_lora_qkv


def _tiny_peft_model(model_type, num_hidden_layers = 1):
    import transformers
    from peft import LoraConfig, get_peft_model

    small = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = num_hidden_layers,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    if model_type == "cohere":
        config, model_cls = transformers.CohereConfig(**small), transformers.CohereForCausalLM
    elif model_type == "gemma":
        config = transformers.GemmaConfig(**small, head_dim = 16)
        model_cls = transformers.GemmaForCausalLM
    elif model_type == "falcon_h1":
        config_cls = getattr(transformers, "FalconH1Config", None)
        if config_cls is None:
            pytest.skip(reason = "FalconH1 needs transformers >= 4.53")
        config = config_cls(
            **small,
            head_dim = 16,
            mamba_d_ssm = 32,
            mamba_n_heads = 2,
            mamba_d_head = 16,
            mamba_n_groups = 1,
            mamba_d_state = 8,
        )
        model_cls = transformers.FalconH1ForCausalLM
    else:
        config, model_cls = transformers.LlamaConfig(**small), transformers.LlamaForCausalLM
    torch.manual_seed(0)
    model = model_cls(config)
    model.max_seq_length = 64
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if model_type != "falcon_h1":
        targets += ["gate_proj", "up_proj", "down_proj"]
    return get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, task_type = "CAUSAL_LM", target_modules = targets)
    )


def _patch_peft_model(monkeypatch, model):
    from peft.tuners.lora.layer import Linear as LoraLinear
    from transformers.trainer import Trainer
    from unsloth.models.llama import FastLlamaModel

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError("not called")

    monkeypatch.setattr(LoraLinear, "forward", LoraLinear.forward)  # undone after the test
    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    return FastLlamaModel.patch_peft_model(model, use_gradient_checkpointing = False)


@pytest.mark.parametrize(
    "model_type,shared", [("cohere", False), ("falcon_h1", True), ("llama", False)]
)
def test_patch_peft_model_marks_parallel_blocks(monkeypatch, model_type, shared):
    model = _patch_peft_model(monkeypatch, _tiny_peft_model(model_type))
    attention = model.base_model.model.model.layers[0].self_attn
    assert attention.apply_qkv is fast_lora.apply_lora_qkv
    assert attention.__dict__.get(fast_lora._QKV_INPUT_SHARED, False) is shared


@pytest.mark.parametrize("activation", [torch.nn.ReLU, torch.nn.GELU])
def test_swiglu_checks_the_activation_of_each_layer(monkeypatch, activation):
    model = _tiny_peft_model("llama", num_hidden_layers = 2)
    first, second = model.base_model.model.model.layers
    first.mlp.act_fn = activation()
    original = first.mlp.forward
    _patch_peft_model(monkeypatch, model)

    assert first.mlp.forward == original
    assert second.mlp.forward.__func__ is fast_lora.apply_lora_mlp_swiglu
    assert first.self_attn.apply_qkv is fast_lora.apply_lora_qkv
    assert first.self_attn.apply_o is fast_lora.apply_lora_o


def test_geglu_checks_the_activation_of_each_layer(monkeypatch):
    model = _tiny_peft_model("gemma", num_hidden_layers = 2)
    first, second = model.base_model.model.model.layers
    first.mlp.act_fn = torch.nn.ReLU()
    original = first.mlp.forward
    _patch_peft_model(monkeypatch, model)

    assert first.mlp.forward == original
    assert second.mlp.forward.__func__ is fast_lora.apply_lora_mlp_geglu_approx


def test_layers_without_a_fused_kernel_add_a_small_lora_first(monkeypatch):
    """Qwen2's q, k and v have a bias, so they run PEFT's forward: a small LoRA must survive its rounding."""
    import transformers
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    small = dict(vocab_size = 64, hidden_size = 256, intermediate_size = 64, num_hidden_layers = 1)
    model = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(**small, num_attention_heads = 2, num_key_value_heads = 2)
    ).bfloat16()
    model.max_seq_length = 64
    config = LoraConfig(
        r = 4, lora_alpha = 4, task_type = "CAUSAL_LM", target_modules = ["q_proj", "v_proj"]
    )
    model = _patch_peft_model(monkeypatch, get_peft_model(model, config))
    layer = model.base_model.model.model.layers[0].self_attn.q_proj.train()
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    X = torch.randn(2, 512, 256).bfloat16()
    with torch.no_grad():
        base = layer(X).float()
        B.normal_()
        update = B.float() @ A.float()
        B.mul_(2e-4 * layer.base_layer.weight.float().norm() / update.norm())
        exact = X.float() @ A.float().t() @ B.float().t()
        share = ((layer(X).float() - base) * exact).sum() / exact.square().sum()
    assert share.item() == pytest.approx(1, abs = 0.1)


@pytest.mark.parametrize("width", [32, 4096])
def test_narrow_fp8_layers_keep_the_old_order(monkeypatch, width):
    import types

    from unsloth.models.loader_utils import _float8_tensor_lora_add

    model = _tiny_peft_model("llama")
    layer = model.base_model.model.model.layers[0].self_attn.q_proj.base_layer
    layer._unsloth_lora_add = types.MethodType(_float8_tensor_lora_add, layer)
    layer.in_features = width
    _patch_peft_model(monkeypatch, model)
    assert hasattr(layer, "_unsloth_lora_add") == (width >= 2048)


def _peft_class_forwards():
    from unsloth_zoo.compiler import get_lora_layer_modules
    return {cls: cls.__dict__.get("forward") for cls, _, _ in get_lora_layer_modules()}


@pytest.fixture
def peft_forwards(monkeypatch):
    """PEFT's own forwards, whatever earlier tests patched; undone after the test."""
    from unsloth.models import llama

    for cls, forward in _peft_class_forwards().items():
        if forward is not None:
            monkeypatch.setattr(cls, "forward", forward)
    llama._restore_peft_lora_forwards()
    return _peft_class_forwards()


def _small_chain(
    monkeypatch,
    dropout,
    targets,
    layers = 4,
    dtype = torch.bfloat16,
):
    import transformers
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    config = dict(vocab_size = 64, hidden_size = 64, intermediate_size = 128)
    config.update(num_hidden_layers = layers, num_attention_heads = 4, num_key_value_heads = 4)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**config)).to(dtype)
    model.max_seq_length = 64
    config = LoraConfig(r = 4, lora_dropout = dropout, target_modules = targets)
    config.task_type = "CAUSAL_LM"
    return _patch_peft_model(monkeypatch, get_peft_model(model, config)).train()


@pytest.mark.parametrize("dropout", [0.0, 0.05])
def test_every_peft_layer_of_a_chain_adds_the_lora_first(monkeypatch, peft_forwards, dropout):
    from peft.tuners.lora.layer import Linear

    for _ in range(2):  # a second load keeps the first one's forward
        model = _small_chain(monkeypatch, dropout, ["q_proj", "v_proj"])
    first, taken = Linear.forward.__globals__["lora_first_forward"], []

    def counted(*args):
        out = first(*args)
        taken.append(out is not None)
        return out

    monkeypatch.setitem(Linear.forward.__globals__, "lora_first_forward", counted)
    ids = torch.arange(16).view(1, 16)
    model(input_ids = ids, labels = ids).loss.backward()
    assert taken == [True] * 8
    taken.clear()
    with kernel_utils.vllm_lora_rounding():  # GRPO with vLLM: the base is rounded first there
        model(input_ids = ids, labels = ids)
    assert taken == [False] * 8


def test_every_fused_layer_of_a_chain_adds_the_lora_first_with_dropout(monkeypatch, peft_forwards):
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = _small_chain(monkeypatch, 0.05, names)
    real, taken = fast_lora.matmul_lora, []

    def counted(X, W, W_quant, A, *args, **kwargs):
        taken.append(A is not None and kwargs["fused"] and kwargs["XA"] is not None)
        return real(X, W, W_quant, A, *args, **kwargs)

    monkeypatch.setattr(fast_lora, "matmul_lora", counted)
    X = torch.randn(1, 16, 64).bfloat16().requires_grad_()
    for layer in model.base_model.model.model.layers:
        attention = layer.self_attn
        X = X + attention.apply_o(attention, sum(attention.apply_qkv(attention, X)))
        X = X + layer.mlp(X)
    assert taken == [True] * 28


def test_a_later_load_prints_nothing_and_other_peft_layers_stay(monkeypatch, peft_forwards, capsys):
    for _ in range(2):
        _small_chain(monkeypatch, 0.0, ["q_proj"], layers = 1)
    assert "could not optimize" not in capsys.readouterr().out
    changed = {
        cls.__name__ for cls, f in _peft_class_forwards().items() if f is not peft_forwards[cls]
    }
    assert "Linear" in changed and changed <= {"Linear", "Linear4bit"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_fp16_and_float32_models_keep_pefts_forward(monkeypatch, peft_forwards, dtype):
    _small_chain(monkeypatch, 0.0, ["q_proj"], layers = 1, dtype = dtype)
    assert _peft_class_forwards() == peft_forwards


def test_fsdp1_keeps_and_restores_pefts_forward(monkeypatch, peft_forwards):
    """lora_A and lora_B are FSDP units of their own there: only their own forward gathers them."""
    from peft.tuners.lora.layer import Linear
    from unsloth.models import llama

    monkeypatch.setenv("ACCELERATE_USE_FSDP", "true")
    _small_chain(monkeypatch, 0.0, ["q_proj"], layers = 1)
    assert Linear.forward is peft_forwards[Linear]
    monkeypatch.delenv("ACCELERATE_USE_FSDP")
    _small_chain(monkeypatch, 0.0, ["q_proj"], layers = 1)
    assert Linear.forward is not peft_forwards[Linear]
    llama._restore_peft_lora_forwards()
    assert Linear.forward is peft_forwards[Linear]


@pytest.mark.parametrize("unit", ["lora_A", None])
def test_fsdp2_units_inside_a_lora_layer_restore_pefts_forward(monkeypatch, peft_forwards, unit):
    from peft.tuners.lora.layer import Linear
    from unsloth.models import fsdp2

    model = _small_chain(monkeypatch, 0.0, ["q_proj"], layers = 1)

    class Unit(torch.nn.Linear):
        pass

    if unit:
        layer = model.base_model.model.model.layers[0].self_attn.q_proj
        layer.lora_A["default"].__class__ = Unit
    fsdp2._gate_fused_lora(None, model, {}, Unit)
    assert (Linear.forward is peft_forwards[Linear]) == bool(unit)
