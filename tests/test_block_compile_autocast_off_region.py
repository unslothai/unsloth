# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Qwen4's n-gram layer runs with autocast off. With LoRA on the int8 base its block compile was refused ("Global
autocast(cuda)_enabled state changed while dynamo tracing"), and every linear attention layer after it stayed eager."""

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora as FL
from unsloth.kernels import int8_lora as IL
from unsloth.models import _block_compile as M
from unsloth.models import _dynamo_abandoned_contexts as contexts


@pytest.fixture
def compiled(monkeypatch):
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)  # CI sets it for the whole run
    if not contexts.close_abandoned_contexts():
        pytest.skip("this torch does not trace a backward twice")
    torch._dynamo.reset()
    monkeypatch.setitem(contexts.ABANDONED, "traces", 0)
    real = torch.compile
    return lambda fn: real(fn, backend = "aot_eager")


def _grads(function, leaves):
    for leaf in leaves:
        leaf.grad = None
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = function(*leaves)
    out.float().square().sum().backward()
    assert not torch.is_autocast_enabled("cpu")
    return [out.detach().clone()] + [leaf.grad.clone() for leaf in leaves]


def _same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0)


class ReadsStride(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type = "cpu")
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type = "cpu")
    def backward(ctx, grad):
        (w,) = ctx.saved_tensors
        dx = grad @ w.t()
        return dx if dx.stride(-1) == 1 else dx.contiguous(), None


def test_a_backward_traced_twice_keeps_the_autocast_state(compiled):
    w = torch.randn(4, 4)

    def block(x):
        with torch.autocast("cpu", enabled = False):
            y = ReadsStride.apply(x, w).sin()
        return (y @ w) + 1

    x = torch.randn(4, 4, requires_grad = True)
    want = _grads(block, [x])
    _same(_grads(compiled(block), [x]), want)
    assert contexts.ABANDONED["traces"] >= 1  # the case under test did happen


def _torch_int8_kernels(monkeypatch):
    """The int8 GEMMs in plain torch, so that the traced LoRA backward runs without a GPU."""
    if IL.triton is None:
        pytest.skip("the int8 LoRA base needs Triton")
    rotation = lambda like: IL._hadamard_pm1(like.device, torch.float32) / IL.GROUP**0.5

    def codes(x):
        scale = x.abs().amax(1).clamp_min(1e-30) / 127.0
        return torch.round(x / scale[:, None]).clamp(-127, 127).to(torch.int8), scale

    @torch.autocast("cpu", enabled = False)
    def rotate(x):
        return (x.float().reshape(-1, IL.GROUP) @ rotation(x)).view(x.shape)

    exact = torch.autocast(
        "cpu", enabled = False
    )  # autocast does not reach the Triton kernels either

    @exact
    def forward(xq, xs, wq, ws, XA, Bt, alpha, dtype):
        base = xs[:, None] * (xq.float() @ wq.float().t()) * ws
        return (base + alpha * (XA.float() @ Bt.float())).to(dtype)

    @exact
    def dgrad(
        dyq,
        dys,
        wqt,
        delta,
        dtype,
        lora = None,
    ):
        rows = dys[:, None] * (dyq.float() @ wqt.float().t())
        out = (rows.reshape(-1, IL.GROUP) @ rotation(rows).t()).view(rows.shape)
        if lora is not None:
            left, right, alpha = lora
            out = out + alpha * (left.float() @ right.float())
        return (out if delta is None else out + delta.float()).to(dtype)

    arch = IL._Arch((False, IL._DGRAD_TILE, True, True, False))
    monkeypatch.setattr(IL, "_arch", lambda device: arch)
    monkeypatch.setattr(IL, "_ROCM", False)
    monkeypatch.setattr(IL, "_SHARE_XQ", False)
    monkeypatch.setattr(IL, "_warm_activation_consts", lambda *args: None, raising = False)
    monkeypatch.setattr(IL, "quantize_rotated_rows", lambda x: codes(rotate(x)))
    monkeypatch.setattr(IL, "quantize_rows_scaled", lambda x, scale: codes(x.float() * scale))
    monkeypatch.setattr(IL, "_mm_lora", forward)
    monkeypatch.setattr(IL, "_dgrad_mm", dgrad)
    monkeypatch.setattr(IL._fp8, "fp8_transpose", lambda w: w.t().contiguous())


@pytest.mark.skipif(not FL.TRACE_LORA_FUNCTIONS, reason = "older torch runs LoRA functions eagerly")
@pytest.mark.parametrize("autocast_off", [True, False])
def test_int8_lora_backward_is_traced_once(monkeypatch, compiled, autocast_off):
    _torch_int8_kernels(monkeypatch)
    torch.manual_seed(0)
    size, rank = 2 * IL.GROUP, 8
    weight = torch.nn.Parameter(torch.randn(size, size, dtype = torch.bfloat16), False)
    state = IL.Int8LoRABaseState(weight)
    A = torch.nn.Parameter(torch.randn(rank, size) * 0.1)
    B = torch.nn.Parameter(torch.randn(size, rank) * 0.1)
    used, kernel = [], IL._dgrad_mm
    monkeypatch.setattr(
        IL,
        "_dgrad_mm",
        lambda *a, lora = None: (used.append(lora is not None), kernel(*a, lora = lora))[1],
    )

    def block(x):
        with torch.autocast("cpu", enabled = not autocast_off, dtype = torch.bfloat16):
            y = FL._apply(FL.LoRA_W, x.to(torch.bfloat16), weight, state, A, B, 2.0)
        return y.float() + 1

    x = torch.randn(1, 2 * IL._MIN_ROWS, size, requires_grad = True)
    eager = _grads(lambda x, A, B: block(x), [x, A, B])
    assert used == [True]  # the int8 input gradient ran, with the LoRA term inside
    _same(_grads(lambda x, A, B: compiled(block)(x), [x, A, B]), eager)
    assert used == [True, True]
    assert contexts.ABANDONED["traces"] == 0


class Attention(torch.nn.Module):
    def forward(self, x):
        return x


class LinearAttentionLayer(torch.nn.Module):
    def __init__(
        self,
        extra = None,
        attention = "linear_attn",
    ):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)
        setattr(self, attention, Attention())
        self.extra = extra

    def forward(self, hidden_states, **kwargs):
        if self.extra is not None:
            hidden_states = self.extra(hidden_states)
        return hidden_states + self.proj(hidden_states)


@pytest.fixture
def attempts(monkeypatch):
    """Every block that is compiled; one with an extra part fails."""
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    tried = []

    def fake_compile(fn, **kwargs):
        def region(self, *args, **kw):
            tried.append((self, M._IN_BLOCK[0]))
            if self.extra is not None:
                raise RuntimeError("refused")
            return fn(self, *args, **kw)

        return region

    monkeypatch.setattr(torch, "compile", fake_compile)
    return tried


def test_one_failing_layer_leaves_the_others_compiled(attempts, capsys):
    cls = LinearAttentionLayer
    original = cls.forward
    try:
        M._wrap(cls, {})
        first, ngram, later = cls(), cls(extra = torch.nn.Linear(8, 8)), cls()
        x = torch.randn(2, 4, 8, requires_grad = True)
        for layer in (first, ngram, later):
            layer.train()(x).sum().backward()
        assert first._unsloth_block_mode == later._unsloth_block_mode == M._FULL
        assert ngram._unsloth_block_mode == M._OFF
        # No attention module: a second compile with flex_attention outside could not differ.
        assert [mode for layer, mode in attempts if layer is ngram] == [M._FULL]
        assert "retrying with flex_attention" not in capsys.readouterr().out
    finally:
        cls.forward = original


def test_a_layer_with_attention_still_retries_with_flex_outside(attempts):
    cls = LinearAttentionLayer
    original = cls.forward
    try:
        M._wrap(cls, {})
        layer = cls(extra = torch.nn.Linear(8, 8), attention = "self_attn").train()
        layer(torch.randn(2, 4, 8, requires_grad = True)).sum().backward()
        assert [mode for _, mode in attempts] == [M._FULL, M._SPLIT]
    finally:
        cls.forward = original


def test_layers_with_the_same_parts_are_one_kind():
    plain, other = LinearAttentionLayer(), LinearAttentionLayer()
    other._modules["extra"] = None  # registered, but absent
    assert M._layer_kind(plain) == M._layer_kind(other)
    assert M._layer_kind(plain) != M._layer_kind(LinearAttentionLayer(extra = Attention()))
