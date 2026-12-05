# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block FP8 weights with in_features <= block_size[1] carry a (ceil(out / b0), 1) scale grid. It has one column
like a per-row scale, and was routed as one: weight_dequant raised or scaled the wrong axis, fp8_linear sent it to
the rowwise GEMM."""

from pathlib import Path

import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.kernels import fp8 as F8
from real_accelerator import has_real_cuda

REPO_ROOT = Path(__file__).resolve().parents[1]


def _weights(
    out_f,
    in_f,
    block = (128, 128),
    tag = True,
    device = "cpu",
):
    g = torch.Generator().manual_seed(out_f * 31 + in_f)
    w = (torch.randn(out_f, in_f, generator = g) * 2).to(torch.float8_e4m3fn).to(device)
    s = (torch.rand(-(-out_f // block[0]), -(-in_f // block[1]), generator = g) + 0.5).to(device)
    if tag:
        s.block_size = list(block)
    return w, s


def _reference(w, s, block):
    full = s.float().repeat_interleave(block[0], 0)[: w.shape[0]]
    full = full.repeat_interleave(block[1], 1)[:, : w.shape[1]]
    return w.float() * full


def test_imports_this_tree():
    assert Path(F8.__file__).resolve().is_relative_to(REPO_ROOT)


@pytest.mark.parametrize(
    "out_f, in_f, block, tag",
    [
        ((256, 64, (128, 128), True)),
        ((384, 96, (128, 128), True)),
        (
            (384, 128, (128, 128), True)
        ),  # evenly tiled, host resident: torch expansion, no Triton launch
        (
            (1024, 8, (128, 128), True)
        ),  # 8 scale rows == 8 columns: only the tag tells it from a transposed row scale
        ((200, 100, (64, 128), True)),
        ((256, 64, (128, 128), False)),  # untagged: HF FP8Linear's default 128 x 128
        ((384, 120, (128, 128), False)),
    ],
)
def test_weight_dequant_one_column_block_grid(out_f, in_f, block, tag):
    w, s = _weights(out_f, in_f, block, tag)
    got = F8.weight_dequant(w, s, torch.float32)
    torch.testing.assert_close(got, _reference(w, s, block), rtol = 0, atol = 0)
    # The transposed view dequantizes its stored layout.
    got_t = F8.weight_dequant(w.t(), s, torch.float32)
    torch.testing.assert_close(got_t, _reference(w, s, block).t(), rtol = 0, atol = 0)


def test_row_scales_keep_the_rowwise_paths():
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(256, 64, generator = g)).to(torch.float8_e4m3fn)
    s = torch.rand(256, 1, generator = g) + 0.5
    torch.testing.assert_close(
        F8.weight_dequant(w, s, torch.float32), w.float() * s, rtol = 0, atol = 0
    )
    # Untagged scale as long as x's columns: still the transposed per-row call.
    x = (torch.randn(1024, 8, generator = g)).to(torch.float8_e4m3fn)
    s8 = torch.rand(8, 1, generator = g) + 0.5
    torch.testing.assert_close(
        F8.weight_dequant(x, s8, torch.float32), (x.t().float() * s8).t(), rtol = 0, atol = 0
    )


@pytest.fixture
def routes(monkeypatch):
    calls = []
    monkeypatch.setattr(
        F8, "fp8_block_quant_linear", lambda X, w, s: calls.append("block") or "block"
    )
    monkeypatch.setattr(
        F8, "fbgemm_fp8_linear", lambda X, w, s, b = None: calls.append("rowwise") or "rowwise"
    )
    return calls


@pytest.mark.parametrize("tag", [True, False])
def test_fp8_linear_one_column_grid_dequantizes_with_its_block_size(routes, tag):
    w, s = _weights(256, 64, tag = tag)
    X = torch.randn(3, 64)
    got = F8.fp8_linear(X, w, s)
    torch.testing.assert_close(got, X @ _reference(w, s, (128, 128)).t(), rtol = 1e-5, atol = 1e-4)
    # Per-row (out, 1) scales stay rowwise.
    assert F8.fp8_linear(X, w, torch.rand(256, 1)) == "rowwise"
    assert routes == ["rowwise"]


def test_fp8_linear_transposed_view_dequantizes_the_stored_layout(routes):
    w, s = _weights(256, 64)
    X = torch.randn(3, 256)
    got = F8.fp8_linear(X, w.t(), s)
    torch.testing.assert_close(got, X @ _reference(w, s, (128, 128)), rtol = 1e-5, atol = 1e-4)
    assert routes == []


@pytest.mark.parametrize("view", ["view_as", "t_t"])
def test_fp8_linear_weight_view_keeps_a_non_default_block_size(routes, view):
    w, s = _weights(180, 64, (96, 128), tag = False)
    w.block_size = [96, 128]
    v = w.view_as(w) if view == "view_as" else w.t().t()
    X = torch.randn(2, 64)
    torch.testing.assert_close(
        F8.fp8_linear(X, v, s), X @ _reference(w, s, (96, 128)).t(), rtol = 1e-5, atol = 1e-4
    )


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason = "torch without float8_e8m0fnu (added in 2.7)"
)
def test_host_dequant_with_e8m0_scales():
    w, s = _weights(256, 64)
    s8 = torch.tensor([[1.0], [2.0]]).to(torch.float8_e8m0fnu)
    torch.testing.assert_close(
        F8.weight_dequant(w, s8, torch.float32),
        _reference(w, s8.float(), (128, 128)),
        rtol = 0,
        atol = 0,
    )


def test_lora_parameters_carry_the_module_block_size():
    from unsloth.kernels import utils as U

    w, s = _weights(1024, 8, tag = False)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad = False)
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.arange(1.0, 9.0).view(8, 1), requires_grad = False
    )
    layer.block_size = (128, 128)
    proj = torch.nn.Module()
    proj.base_layer = layer
    proj.weight = layer.weight
    W, W_quant, *_ = U.get_lora_parameters(proj)
    assert list(getattr(W, "block_size", [])) == [128, 128]
    assert F8._one_column_block_grid(W, W_quant) == [128, 128]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA required")
@pytest.mark.parametrize("in_f", [64, 128])
def test_fp8_linear_one_column_grid_matches_the_dequantized_matmul_on_gpu(in_f):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    w, s = _weights(384, in_f, device = "cuda")
    X = torch.randn(2, 5, in_f, device = "cuda", dtype = dtype)
    got = F8.fp8_linear(X, w, s)
    want = X.float() @ _reference(w, s, (128, 128)).t()
    deq = F8.weight_dequant(w, s, torch.float32)
    torch.testing.assert_close(deq, _reference(w, s, (128, 128)), rtol = 0, atol = 0)
    assert got.shape == want.shape
    err = (got.float() - want).abs().max().item()
    assert err <= 0.02 * want.abs().max().item(), err


def test_fp8_linear_ambiguous_untagged_scale_keeps_the_rowwise_reading(routes):
    # (1024, 8) weight, untagged (8, 1) scale: as long as the weight's columns, so the reading main had stays.
    g = torch.Generator().manual_seed(1)
    w = torch.randn(1024, 8, generator = g).to(torch.float8_e4m3fn)
    s8 = torch.rand(8, 1, generator = g) + 0.5
    assert F8._one_column_block_grid(w, s8) is None
    assert F8.fp8_linear(torch.randn(2, 8), w, s8) == "rowwise"
    s8.block_size = [128, 128]  # tagged: a block grid
    assert F8._one_column_block_grid(w, s8) == [128, 128]


def test_single_scale_stays_per_tensor():
    w = torch.randn(128, 32).to(torch.float8_e4m3fn)
    assert F8._one_column_block_grid(w, torch.ones(1, 1)) is None
    assert F8._one_column_block_grid(w.t().t(), torch.ones(1, 1)) is None


def test_block_size_tag_survives_a_transposed_view():
    w, s = _weights(200, 100, (64, 128), tag = False)
    w.block_size = [64, 128]  # FP8Linear's patched forward tags the weight only
    got = F8.weight_dequant(w.t(), s, torch.float32)
    torch.testing.assert_close(got, _reference(w, s, (64, 128)).t(), rtol = 0, atol = 0)


def test_fp8_linear_one_column_adds_bias_in_the_output_dtype():
    w, s = _weights(256, 64)
    X = torch.randn(3, 64, dtype = torch.bfloat16)
    out = F8.fp8_linear(X, w, s, torch.ones(256))
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out, (X @ _reference(w, s, (128, 128)).t().to(X.dtype)) + 1, rtol = 2e-2, atol = 2e-2
    )


def _fp8_linear_module(w, s, block):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad = False)
    layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad = False)
    layer.block_size = block
    layer.bias = None
    return layer


def test_module_block_size_reaches_the_scale_for_compiled_weight_views():
    w, s = _weights(200, 100, (64, 128), tag = False)
    layer = _fp8_linear_module(w, s, (64, 128))
    seen = []
    F8.module_forward_patch(lambda X, W, S: seen.append(1) or X, "weight_scale_inv")(
        layer, torch.randn(2, 100)
    )
    assert seen and list(getattr(layer.weight_scale_inv, "block_size", [])) == [64, 128]
    X = torch.randn(2, 200)
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda x: F8.fp8_linear(x, layer.weight.t(), layer.weight_scale_inv),
        backend = "eager",
        fullgraph = True,
    )
    torch.testing.assert_close(compiled(X), X @ _reference(w, s, (64, 128)), rtol = 1e-5, atol = 1e-4)


@pytest.mark.parametrize(
    "x_dtype, autocast_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_one_column_route_keeps_the_input_dtype_under_autocast(x_dtype, autocast_dtype):
    from unsloth.kernels import utils as U

    w, s = _weights(1024, 8)
    w.block_size = [128, 128]
    x = torch.randn(3, 8, dtype = x_dtype, requires_grad = True)
    a = torch.randn(4, 8, dtype = x_dtype, requires_grad = True)
    b = torch.randn(1024, 4, dtype = x_dtype, requires_grad = True)
    xa = x @ a.t()
    with torch.autocast("cpu", dtype = autocast_dtype):
        assert F8.fp8_linear(x, w, s, torch.ones(1024)).dtype == x_dtype
        y = U.matmul_lora(x, w, s, a, b, 0.5, fused = False, XA = xa)
    assert y.dtype == x_dtype
    y.float().sum().backward()
    assert all(t.grad is not None and t.grad.count_nonzero() > 0 for t in (x, a, b))


@pytest.mark.parametrize(
    "x_dtype, autocast_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ],
)
def test_one_column_route_lora_computes_xa_under_autocast(x_dtype, autocast_dtype):
    # Without a caller's XA, matmul_lora computes X @ A.t() under autocast (the autocast dtype) and accumulates it in
    # place into the X.dtype base output.
    from unsloth.kernels import utils as U

    w, s = _weights(1024, 8)
    w.block_size = [128, 128]
    x = torch.randn(3, 8, dtype = x_dtype, requires_grad = True)
    a = torch.randn(4, 8, dtype = x_dtype, requires_grad = True)
    b = torch.randn(1024, 4, dtype = x_dtype, requires_grad = True)
    with torch.autocast("cpu", dtype = autocast_dtype):
        y = U.matmul_lora(x, w, s, a, b, 0.5, fused = False)
    assert y.dtype == x_dtype
    y.float().sum().backward()
    assert all(t.grad is not None and t.grad.count_nonzero() > 0 for t in (x, a, b))


def test_one_column_route_adds_the_bias_before_narrowing_to_fp16():
    # 73728 - 60000 fits fp16; 73728 alone does not.
    w = torch.full((1024, 8), 448.0).to(torch.float8_e4m3fn)
    s = torch.full((8, 1), 640.0 / 448.0)  # (1024 / 128, 1) block grid, dequantized weight 640
    w.block_size = [128, 128]
    x = torch.full((1, 8), 14.4, dtype = torch.float16)  # 8 x 14.4 x 640 = 73728
    bias = torch.full((1024,), -60000.0)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = F8.fp8_linear(x, w, s, bias)
    assert out.dtype == torch.float16 and bool(torch.isfinite(out).all())


def test_evenly_tiled_one_column_grid_on_the_host_skips_triton():
    from unsloth.kernels import utils as U

    w, s = _weights(384, 128)
    want = _reference(w, s, (128, 128))
    X = torch.randn(2, 128)
    torch.testing.assert_close(F8.fp8_linear(X, w, s), X @ want.t(), rtol = 1e-5, atol = 1e-4)
    X3 = torch.randn(1, 1, 128)
    torch.testing.assert_close(
        U.fast_linear_forward(_fp8_linear_module(w, s, (128, 128)), X3),
        X3 @ want.t(),
        rtol = 1e-5,
        atol = 1e-4,
    )
    meta = F8.weight_dequant(w.to("meta"), s.to("meta"), torch.float32)
    assert meta.shape == (384, 128) and meta.device.type == "meta"
