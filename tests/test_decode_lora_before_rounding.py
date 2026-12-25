# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One decode step of a 16-bit layer adds the LoRA before the bf16 rounding (kernels/utils.py fast_linear_forward), so
generation sees a small adapter as the training forward does."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.kernels import utils as U

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda" and not torch.cuda.is_bf16_supported(including_emulation = False):
    DEVICE = "cpu"


@pytest.fixture
def layer(monkeypatch):
    """call(X, lora=True, **kw) -> the layer's output; a LoRA of 0.02% of the weight, half a rounding step or less."""
    g = torch.Generator().manual_seed(0)
    make = lambda *shape: torch.randn(*shape, generator = g)
    W, A = (make(256, 512) * 0.02).to(DEVICE, torch.bfloat16), make(16, 512).to(DEVICE)
    B = (make(256, 16) * 2e-4 * 0.02 / 4).to(DEVICE)
    now = {}
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: now["p"])
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    # The one launch kernels of some cards round once by themselves.
    monkeypatch.setattr(U, "_ROCM_SKINNY_LINEAR", False)
    monkeypatch.setattr(U, "_DECODE_LORA_FIRST", True)  # off by default on Radeon

    def call(
        X,
        lora = True,
        bias = None,
        **kw,
    ):
        now["p"] = (W, None, A, B if lora else B * 0, 2.0, bias)
        with torch.no_grad():
            return U.fast_linear_forward(torch.nn.Linear(1, 1), X, **kw)

    exact = lambda X: 2.0 * (X.double() @ A.bfloat16().double().t()) @ B.bfloat16().double().t()
    return call, exact


def _inputs(rows, n = 24):
    g = torch.Generator().manual_seed(rows)
    return [torch.randn(rows, 1, 512, generator = g).to(DEVICE, torch.bfloat16) for _ in range(n)]


def _share(call, exact, rows, **kw):
    got = want = 0.0
    for X in _inputs(rows):
        e = exact(X)
        got += ((call(X, **kw).double() - call(X, lora = False, **kw).double()) * e).sum().item()
        want += e.square().sum().item()
    return got / want


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_a_small_lora_keeps_its_effect(layer, rows):
    assert _share(*layer, rows) == pytest.approx(1, abs = 0.05)


@pytest.mark.parametrize("rows", [2, 4])
def test_rows_that_lie_apart(layer, rows):
    """From two rows on, q, k and v read the MLP's result out of a wider buffer."""
    call, exact = layer

    def apart(X, **kw):
        wide = torch.zeros((*X.shape[:2], 1024), device = X.device, dtype = X.dtype)
        wide[:, :, :512] = X
        return call(wide[:, :, :512], **kw)

    assert _share(apart, exact, rows) == pytest.approx(1, abs = 0.05)
    X = _inputs(rows, 1)[0]
    torch.testing.assert_close(apart(X), call(X), rtol = 1e-2, atol = 1e-2)


def test_the_old_order_drops_most_of_it(layer, monkeypatch):
    monkeypatch.setattr(U, "_DECODE_LORA_FIRST", False)
    assert _share(*layer, 4) < 0.3


@pytest.mark.parametrize("rows", [1, 4])
def test_the_callers_buffers_are_filled(layer, rows):
    call, exact = layer
    X = _inputs(rows, 1)[0]
    bias = torch.randn(256, device = DEVICE, dtype = torch.bfloat16)
    out = torch.full((rows, 1, 256), float("nan"), device = DEVICE, dtype = torch.bfloat16)
    temp = torch.empty((16,) if rows == 1 else (rows, 16), device = DEVICE, dtype = torch.bfloat16)
    got = call(X, out = out, temp_lora = temp, bias = bias)
    assert got.data_ptr() == out.data_ptr() and torch.equal(got, call(X, bias = bias))


def test_the_mlps_buffer(layer):
    """The MLP's input and output are two halves of one block, with gaps between the rows."""
    call, _ = layer
    X = _inputs(4, 1)[0]
    block = torch.empty((4, 1, 1024), device = DEVICE, dtype = torch.bfloat16)
    block[:, :, :512] = X
    out = block[:, :, 512:768]
    assert call(block[:, :, :512], out = out).data_ptr() == out.data_ptr()
    assert torch.equal(out, call(X)) and torch.equal(block[:, :, :512], X)


def test_another_autocast(layer):
    call, _ = layer
    for rows in (1, 4):
        X = _inputs(rows, 1)[0]
        with torch.autocast(DEVICE, dtype = torch.float16):
            got = call(X)
        assert got.dtype is torch.bfloat16
        torch.testing.assert_close(got, call(X), rtol = 1e-2, atol = 1e-2)


def test_a_gradient_keeps_the_old_order(layer):
    call, _ = layer
    X = _inputs(4, 1)[0]
    call(X)
    W, _, A, B = U.get_lora_parameters_bias(None)[:4]
    with torch.enable_grad():
        assert not U._decode_lora_first_ok(X, W, A.clone().requires_grad_(), B, None)
        assert U._decode_lora_first_ok(X, W, A, B, None)


def test_fp16_keeps_the_old_order(layer):
    call, _ = layer
    call(_inputs(1, 1)[0])
    W, _, A, B = U.get_lora_parameters_bias(None)[:4]
    assert not U._decode_lora_first_ok(_inputs(1, 1)[0].half(), W.half(), A, B, None)


@pytest.mark.parametrize("dropout", [0.0, 0.05])
@pytest.mark.parametrize("rows", [1, 4])
def test_every_layer_of_a_chain(monkeypatch, layer, rows, dropout):
    """All layers of a chain of MLPs take the new order; with a lora_dropout none does, as in prefill and training."""
    from unsloth.models.llama import fast_swiglu_inference

    def proj(n_in, n_out):
        p = torch.nn.Linear(1, 1)
        W = (torch.randn(n_out, n_in) * 0.02).to(DEVICE, torch.bfloat16)
        A, B = torch.randn(16, n_in).to(DEVICE), (torch.randn(n_out, 16) * 1e-6).to(DEVICE)
        p.weights = (W, None, A, B, 2.0, None)
        p.active_adapters = ["default"]
        kind = torch.nn.Dropout(dropout) if dropout else torch.nn.Identity()
        p.lora_dropout = torch.nn.ModuleDict({"default": kind})
        return p.eval()

    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda p: p.weights)
    taken, add = [], U._add_product
    monkeypatch.setattr(U, "_add_product", lambda *a: (taken.append(1), add(*a))[1])
    X = _inputs(rows, 1)[0]
    with torch.no_grad():
        for _ in range(4):
            mlp = torch.nn.Module()
            mlp.gate_proj, mlp.up_proj = proj(512, 1024), proj(512, 1024)
            mlp.down_proj = proj(1024, 512)
            X = X + fast_swiglu_inference(mlp, X)
    assert len(taken) == (0 if dropout else 12) and X.isfinite().all()


def test_partial_sums_in_bf16_are_off_for_the_product_only(monkeypatch):
    flags = torch.backends.cuda.matmul
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    before = flags.allow_bf16_reduced_precision_reduction
    seen = []

    class Out:
        def addmm_(self, X, Wt, beta):
            seen.append(flags.allow_bf16_reduced_precision_reduction)
            if X == "breaks":
                raise ZeroDivisionError

    try:
        for setting in (True, False):
            flags.allow_bf16_reduced_precision_reduction = setting
            U._add_product(Out().addmm_, "X", None, 2.0)
            with pytest.raises(ZeroDivisionError):
                U._add_product(Out().addmm_, "breaks", None, 2.0)
            assert flags.allow_bf16_reduced_precision_reduction is setting
        assert seen == [False] * 4
    finally:
        flags.allow_bf16_reduced_precision_reduction = before
