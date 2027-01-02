# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Base + LoRA is rounded once, with no 16-bit dequant saved."""

import pytest
import torch
from torch import nn

pytest.importorskip("triton")
peft = pytest.importorskip("peft")

import unsloth  # noqa: E402, F401
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402
from unsloth.kernels import utils as U  # noqa: E402
from unsloth.kernels.fp4_quantize import fp4_quantize_weight  # noqa: E402
from unsloth.models.loader_utils import (  # noqa: E402
    _UnslothNVFP4Linear,
    _unsloth_compressed_tensors_nvfp4_forward,
)
from unsloth.models.mxfp4_compressed_linear import Mxfp4PackedLinear  # noqa: E402
from unsloth_zoo.compiler import patch_lora_forwards  # noqa: E402

BF16 = torch.bfloat16
K, N, M, R = 256, 192, 1024, 8


@pytest.fixture(scope = "module", autouse = True)
def _patched_peft():
    before = LoraLinear.forward
    patch_lora_forwards({})
    assert "lora_first_forward" in LoraLinear.forward.__code__.co_names
    yield
    LoraLinear.forward = before


@pytest.fixture
def first_calls(monkeypatch):
    calls = []
    globals_ = LoraLinear.forward.__globals__
    real = globals_["lora_first_forward"]

    def spy(*args):
        out = real(*args)
        calls.append(out is not None)
        return out

    monkeypatch.setitem(globals_, "lora_first_forward", spy)
    return calls


def _make_nvfp4_base(base_bias = False, seed = 0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(N, K, generator = g) * 0.02).to(BF16)
    packed, scale, global_scale = fp4_quantize_weight(w, "nvfp4")
    base = nn.Linear(K, N, bias = base_bias, dtype = BF16)
    if base_bias:
        with torch.no_grad():
            base.bias.normal_(std = 0.01, generator = g)
    del base._parameters["weight"]
    base._parameters["weight_packed"] = nn.Parameter(packed, requires_grad = False)
    base._parameters["weight_scale"] = nn.Parameter(scale, requires_grad = False)
    base._parameters["weight_global_scale"] = nn.Parameter(global_scale, requires_grad = False)
    base.__class__ = _UnslothNVFP4Linear
    base._unsloth_nvfp4_dtype = BF16
    base.__dict__.pop("forward", None)
    from unsloth.kernels.nvfp4 import nvfp4_dequantize

    dense = nvfp4_dequantize(packed, scale, global_scale, BF16)
    return base, dense


def _make_mxfp4_base(base_bias = False, seed = 0):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (N, K // 2), dtype = torch.uint8, generator = g)
    scale = torch.randint(118, 122, (N, K // 32), dtype = torch.uint8, generator = g)
    base = Mxfp4PackedLinear.__new__(Mxfp4PackedLinear)
    nn.Module.__init__(base)
    base.in_features, base.out_features = K, N
    base.compute_dtype = BF16
    base.weight_packed = nn.Parameter(packed, requires_grad = False)
    base.weight_scale = nn.Parameter(scale, requires_grad = False)
    if base_bias:
        b = torch.randn(N, generator = g, dtype = BF16) * 0.01
        base.bias = nn.Parameter(b, requires_grad = False)
    else:
        base.register_parameter("bias", None)
    return base, base.dequantize_weight(BF16)


def _wrap_peft(
    base,
    dense,
    size = 2e-4,
    lora_bias = False,
):
    torch.manual_seed(0)
    cfg = peft.LoraConfig(r = R, lora_alpha = R, target_modules = ["0"], lora_bias = lora_bias)
    seq = nn.Sequential(base)
    peft_model = peft.get_peft_model(seq, cfg, autocast_adapter_dtype = False)
    layer = peft_model.base_model.model[0]
    A = layer.lora_A["default"].weight
    B = layer.lora_B["default"].weight
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        A.copy_(torch.randn(A.shape, generator = g, dtype = BF16))
        B.copy_(torch.randn(B.shape, generator = g, dtype = BF16))
        B.mul_(size * dense.float().norm() / (B.float() @ A.float()).norm())
        if lora_bias:
            layer.lora_B["default"].bias.copy_(torch.randn(N, generator = g, dtype = BF16) * 1e-5)
    layer.to(BF16).train()
    return layer


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("lora_bias", [False, True])
def test_peft_fp4_small_lora_keeps_its_effect_without_saving_16bit_weight(
    first_calls, kind, base_bias, lora_bias
):
    maker = _make_nvfp4_base if kind == "nvfp4" else _make_mxfp4_base
    base, dense = maker(base_bias = base_bias)
    layer = _wrap_peft(base, dense, lora_bias = lora_bias)

    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, M // 2, K, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(2, M // 2, N, generator = g, dtype = BF16)

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = layer(x)
    assert first_calls == [True]
    # No dequantized [N, K] 16-bit weight is saved for backward.
    assert not any(
        t.is_floating_point() and t.element_size() >= 2 and t.numel() == N * K for t in saved
    )

    params = [p for p in layer.parameters() if p.requires_grad]
    grads = torch.autograd.grad(y, [x, *params], dy)

    # Exact FP32 reference on the same decoded base weight.
    ref_base = nn.Linear(K, N, bias = base_bias, dtype = torch.float32)
    with torch.no_grad():
        ref_base.weight.copy_(dense.float())
        if base_bias:
            ref_base.bias.copy_(base.bias.float())
    A = layer.lora_A["default"].weight.detach().float()
    B = layer.lora_B["default"].weight.detach().float()
    lb = (
        layer.lora_B["default"].bias.detach().float()
        if lora_bias and layer.lora_B["default"].bias is not None
        else None
    )
    term = (x.detach().float() @ A.t()) @ B.t()
    if lb is not None:
        term = term + lb

    with torch.no_grad():
        saved_B = layer.lora_B["default"].weight.clone()
        layer.lora_B["default"].weight.zero_()
        if lb is not None:
            saved_lb = layer.lora_B["default"].bias.clone()
            layer.lora_B["default"].bias.zero_()
        off = layer(x.detach())
        layer.lora_B["default"].weight.copy_(saved_B)
        if lb is not None:
            layer.lora_B["default"].bias.copy_(saved_lb)

    kept = ((y.detach().float() - off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1

    # Verify gradients against dense BF16 base wrapped in the same PEFT LoRA.
    dense_base = nn.Linear(K, N, bias = base_bias, dtype = BF16)
    with torch.no_grad():
        dense_base.weight.copy_(dense)
        if base_bias:
            dense_base.bias.copy_(base.bias)
    dense_layer = _wrap_peft(dense_base, dense, lora_bias = lora_bias)
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = dense_layer(x_ref)
    ref_params = [p for p in dense_layer.parameters() if p.requires_grad]
    ref_grads = torch.autograd.grad(y_ref, [x_ref, *ref_params], dy)
    assert torch.equal(y.detach(), y_ref.detach())
    for g_got, g_ref in zip(grads, ref_grads):
        torch.testing.assert_close(g_got, g_ref, rtol = 2e-2, atol = 1e-4)


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4"])
def test_compiled_peft_fp4_rounds_once_and_saves_no_16bit_weight(kind):
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("torch < 2.10 keeps PEFT's order under compile")
    maker = _make_nvfp4_base if kind == "nvfp4" else _make_mxfp4_base
    base, dense = maker(base_bias = True)
    layer = _wrap_peft(base, dense)
    g = torch.Generator().manual_seed(19)
    x = torch.randn(2, 160, K, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(2, 160, N, generator = g, dtype = BF16)

    eager_y = layer(x)
    params = [p for p in layer.parameters() if p.requires_grad]
    eager_grads = torch.autograd.grad(eager_y, [x, *params], dy)

    compiled = torch.compile(layer, backend = "aot_eager", fullgraph = True)
    x_c = x.detach().clone().requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        comp_y = compiled(x_c)
    assert not any(
        t.is_floating_point() and t.element_size() >= 2 and t.numel() == N * K for t in saved
    )
    comp_grads = torch.autograd.grad(comp_y, [x_c, *params], dy)
    assert torch.equal(comp_y.detach(), eager_y.detach())
    for a, b in zip(comp_grads, eager_grads):
        torch.testing.assert_close(a, b, rtol = 2e-2, atol = 1e-4)


@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4"])
def test_tensor_parallel_shard_rounds_once_as_one_gpu(kind, base_bias):
    from unsloth.models import tp_native as tp

    maker = _make_nvfp4_base if kind == "nvfp4" else _make_mxfp4_base
    base, dense = maker(base_bias = base_bias)
    layer = _wrap_peft(base, dense)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, M // 2, K, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(2, M // 2, N, generator = g, dtype = BF16)
    params = [p for p in layer.parameters() if p.requires_grad]
    one = layer(x)
    want = (one, *torch.autograd.grad(one, [x, *params], dy))
    base.__dict__["_unsloth_tp_packed4"] = (kind, tp.COLWISE)
    layer._unsloth_tp_style = tp.COLWISE
    shard = tp._tp_projection_compute(layer, x)
    got = (shard, *torch.autograd.grad(shard, [x, *params], dy))
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    if not tp._TP_LORA_NO_COMPILED_ADDMM:
        run = torch.compile(tp._tp_projection_compute, backend = "aot_eager", fullgraph = True)
        assert torch.equal(run(layer, x), one)


def test_compiled_grad_enabled_matmul_lora_nvfp4_rounds_once():
    g = torch.Generator().manual_seed(23)
    w = (torch.randn(N, K, generator = g) * 0.02).to(BF16)
    packed, scale, global_scale = fp4_quantize_weight(w, "nvfp4")
    state = U.NVFP4QuantState(scale, global_scale, (N, K), BF16)
    from unsloth.kernels.nvfp4 import nvfp4_dequantize

    dense = nvfp4_dequantize(packed, scale, global_scale, BF16)
    x = torch.randn(1, M, K, generator = g, dtype = BF16, requires_grad = True)
    dy = torch.randn(1, M, N, generator = g, dtype = BF16)
    A = nn.Parameter(torch.randn(R, K, generator = g, dtype = BF16))
    B_init = torch.randn(N, R, generator = g)
    B_init *= 2e-4 * dense.float().norm() / (B_init @ A.detach().float()).norm()
    B = nn.Parameter(B_init.to(BF16))

    compiled = torch.compile(
        lambda inp: U.matmul_lora(inp, packed, state, A, B, 1.0, use_global_buffer = False),
        backend = "aot_eager",
    )
    y = compiled(x)
    gx, gA, gB = torch.autograd.grad(y, (x, A, B), dy)

    with torch.no_grad():
        B_zero = nn.Parameter(torch.zeros_like(B))
        off = torch.compile(
            lambda inp: U.matmul_lora(inp, packed, state, A, B_zero, 1.0, use_global_buffer = False),
            backend = "aot_eager",
        )(x.detach())
    term = (x.detach().float() @ A.detach().float().t()) @ B.detach().float().t()
    kept = ((y.detach().float() - off.float()) * term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = U.matmul_lora(x_ref, dense, None, A, B, 1.0, use_global_buffer = False)
    gx_r, gA_r, gB_r = torch.autograd.grad(y_ref, (x_ref, A, B), dy)
    assert torch.equal(y.detach(), y_ref.detach())
    for got, want in ((gx, gx_r), (gA, gA_r), (gB, gB_r)):
        torch.testing.assert_close(got, want, rtol = 2e-2, atol = 1e-4)


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("compiled", [False, True])
def test_up_to_256_rows_keep_the_order_of_before(first_calls, kind, compiled, monkeypatch):
    if compiled and tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("torch < 2.10 keeps PEFT's order under compile")
    base, dense = (_make_nvfp4_base if kind == "nvfp4" else _make_mxfp4_base)()
    layer = _wrap_peft(base, dense)
    x = torch.randn(1, 257, K, generator = torch.Generator().manual_seed(3), dtype = BF16)
    with monkeypatch.context() as off:
        off.setitem(LoraLinear.forward.__globals__, "lora_first_forward", lambda *_: None)
        before = {rows: layer(x[:, :rows]).detach() for rows in (256, 257)}
    run = torch.compile(layer, backend = "aot_eager", dynamic = True) if compiled else layer
    assert torch.equal(run(x[:, :256]).detach(), before[256])
    assert not torch.equal(run(x).detach(), before[257])
    if not compiled:
        assert first_calls == [False, True]


def test_up_to_256_rows_keep_the_order_of_before_in_a_compiled_matmul_lora():
    base, dense = _make_nvfp4_base()
    packed, state = (
        base.weight_packed,
        U.NVFP4QuantState(base.weight_scale, base.weight_global_scale, (N, K), BF16),
    )
    g = torch.Generator().manual_seed(23)
    x = torch.randn(1, 257, K, generator = g, dtype = BF16)
    A = nn.Parameter(torch.randn(R, K, generator = g, dtype = BF16))
    B = nn.Parameter((torch.randn(N, R, generator = g) * 1e-5).to(BF16))
    f = torch.compile(
        lambda inp: U.matmul_lora(inp, packed, state, A, B, 1.0, use_global_buffer = False),
        backend = "aot_eager",
    )
    with torch.no_grad():
        want = {r: (x[0, :r] @ dense.t()).addmm(x[0, :r] @ A.t(), B.t()) for r in (256, 257)}
    assert torch.equal(f(x[:, :256]).detach()[0], want[256])
    assert not torch.equal(f(x).detach()[0], want[257])


def test_the_wider_packed_nvfp4_kernel_hands_over_its_float32_sum(monkeypatch):
    # The card's branch when a user raises its row limit, with the kernel replaced by its definition: no 16-bit weight is built.
    from unsloth.kernels import nvfp4 as NV

    base, dense = _make_nvfp4_base()
    packed, scale, global_scale = base.weight_packed, base.weight_scale, base.weight_global_scale
    g = torch.Generator().manual_seed(5)
    x = torch.randn(300, K, generator = g, dtype = BF16)
    delta = torch.randn(300, N, generator = g, dtype = BF16) * 1e-4
    exact = x.float() @ dense.float().t()
    asked = []

    def fused(
        X,
        *_,
        dtype = None,
    ):
        asked.append(dtype)
        return exact[: X.shape[0]].to(dtype or X.dtype, copy = True)

    def no_decode(*_, **__):
        raise AssertionError("built the 16-bit weight")

    monkeypatch.setattr(NV, "_fused_ok", lambda *a, **k: True)
    monkeypatch.setattr(NV, "_nvfp4_matmul_fwd_fused", fused)
    monkeypatch.setattr(NV, "nvfp4_dequantize", no_decode)
    out = NV.nvfp4_linear_add(delta, x, packed, scale, global_scale)
    assert asked == [torch.float32]
    assert torch.equal(out, (exact + delta.float()).to(BF16))
