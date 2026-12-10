# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fused LoRA QKV / O on inputs other than a contiguous [batch, seq_len, hidden] tensor (#21869).

- A 2D [N, hidden] input (routed MoE tokens) passed the forward and failed the backward, which unpacked
  three dims from X.
- A sliced or transposed 3D input failed the forward's flattening .view().
- A QKV input that an earlier sibling branch of the same layer also reads (FalconH1's Mamba mixer) was
  overwritten by LoRA_QKV's in-place dX, and the sibling's backward then failed. Cohere's MLP runs after
  its attention, so the MLP stays out of place there and QKV, whose backward runs last, stays in place.

Each case is checked against PEFT's own forward in float64 on CPU (the QKV and O kernels are not Triton).
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fused_lora_dropout_bias import H, _peft_block  # noqa: E402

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
    """Runs fn on select(x0 * 1) (a non-leaf, as a decoder layer's normed input is) and backprops a
    fixed random cotangent; returns the outputs, dL/dx0 and every LoRA gradient."""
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
    """Stands in for FalconH1's Mamba mixer: reads the same hidden states as the attention, before it,
    and keeps them for its own backward."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.weight = torch.nn.Parameter(torch.randn(H, H, dtype = DTYPE) * 0.1)

    def forward(self, X):
        return torch.tanh(X @ self.weight)  # the matmul saves X for the weight gradient


def _parallel_block(block, sibling, qkv):
    def run(hidden_states):
        side = sibling(hidden_states)  # runs first, as FalconH1's mamba does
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
    # The flag is opt-in: without it, a sibling that saved X sees the in-place dX, as before.
    model, block = _peft_block("cpu", DTYPE, 0.0)
    x0, select = _inputs("contiguous")
    with pytest.raises(RuntimeError, match = "inplace operation"):
        _grads(model, _parallel_block(block, _SiblingBranch(), _qkv_fused(block)), x0, select)


def test_qkv_before_its_sibling_stays_in_place():
    # Cohere: the MLP runs after the attention, so its backward runs first and LoRA_QKV, whose backward
    # comes last, may still write dX into X. No flag is needed there.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "the fused MLP runs Triton kernels")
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
    # A strided X is flattened into a copy, so the in-place dX lands in the copy, never in the caller's tensor.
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
    # Callers find patched layers with `apply_qkv is apply_lora_qkv`; the flag must not wrap the function.
    model, block = _peft_block("cpu", DTYPE, 0.0)
    block.apply_qkv = fast_lora.apply_lora_qkv
    block.__dict__[fast_lora._QKV_INPUT_SHARED] = True
    assert block.apply_qkv is fast_lora.apply_lora_qkv


def _tiny_peft_model(model_type):
    import transformers
    from peft import LoraConfig, get_peft_model

    small = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    if model_type == "cohere":
        config, model_cls = transformers.CohereConfig(**small), transformers.CohereForCausalLM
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


@pytest.mark.parametrize(
    "model_type,shared", [("cohere", False), ("falcon_h1", True), ("llama", False)]
)
def test_patch_peft_model_marks_parallel_blocks(monkeypatch, model_type, shared):
    from transformers.trainer import Trainer
    from unsloth.models.llama import FastLlamaModel

    def _fast_inner_training_loop(*args, **kwargs):  # what Unsloth's Trainer patch installs
        raise AssertionError("not called")

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model = FastLlamaModel.patch_peft_model(
        _tiny_peft_model(model_type), use_gradient_checkpointing = False
    )
    attention = model.base_model.model.model.layers[0].self_attn
    assert attention.apply_qkv is fast_lora.apply_lora_qkv
    assert attention.__dict__.get(fast_lora._QKV_INPUT_SHARED, False) is shared
