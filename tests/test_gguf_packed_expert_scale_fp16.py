# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _param(scale, cols = 128):
    cls = gp.gguf_expert_param_class()
    if cls is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    blocks = torch.zeros((2, 32, ref.row_bytes(t, cols)), dtype = torch.uint8)
    return cls(
        blocks, ggml_type = t, packed_cols = cols, packed_dtype = torch.float16, packed_scales = scale
    )


def _patch(
    monkeypatch,
    weight = 1.0,
    seen = None,
):
    # The zoo kernel accumulates in float32 and stores in x.dtype.
    def grouped_mm(x, packed, ggml_type, shape, counts, transpose_b):
        if seen is not None:
            seen.append(x)
        w = torch.full(shape[1:], weight)
        return (x.float() @ (w.t() if transpose_b else w)).to(x.dtype)

    def dequantize(
        packed,
        ggml_type,
        shape,
        dtype = torch.float32,
    ):
        return torch.full(tuple(shape), weight, dtype = dtype)

    ops = gp.gguf_ops()
    patched = type(ops)(**{**vars(ops), "grouped_mm": grouped_mm, "dequantize": dequantize})
    monkeypatch.setattr(gp, "gguf_ops", lambda: patched)


@pytest.mark.parametrize("transpose_b", [True, False])
def test_scaled_fp16_expert_product_does_not_overflow(monkeypatch, transpose_b):
    _patch(monkeypatch)
    width = 128 if transpose_b else 32
    # Unscaled outputs of 96,000 pass fp16's 65,504; scaled ones fit.
    x = torch.full((3, width), 96000.0 / width, dtype = torch.float16)
    out = _param(torch.tensor([0.25, 0.5])).packed_grouped_mm(x, torch.tensor([1, 2]), transpose_b)
    assert out.shape == (3, 32 if transpose_b else 128)
    want = torch.tensor([0.25, 0.5, 0.5])[:, None] * 96000.0
    torch.testing.assert_close(out.float(), want.expand_as(out), rtol = 2e-3, atol = 0)


@pytest.mark.parametrize("transpose_b", [True, False])
def test_small_fp16_rows_and_scales_keep_precision(monkeypatch, transpose_b):
    _patch(monkeypatch)
    width = 128 if transpose_b else 32
    torch.manual_seed(0)
    # x * s is an fp16 subnormal, but the summed output is normal.
    x = ((torch.rand(3, width) + 0.5) * 1e-3).half()
    out = _param(torch.tensor([4e-3, 8e-3])).packed_grouped_mm(x, torch.tensor([1, 2]), transpose_b)
    scale = torch.tensor([4e-3, 8e-3, 8e-3], dtype = torch.float64)[:, None]
    want = x.double().sum(1, keepdim = True) * scale
    torch.testing.assert_close(out.double(), want.expand_as(out), rtol = 1e-3, atol = 0)


@pytest.mark.parametrize("cols, weight, want", [(128, 1024.0, 32.0), (4096, 4096.0, 4096.0)])
def test_lifted_fp16_rows_never_overflow_large_weights(monkeypatch, cols, weight, want):
    # A lift bounded only by the input max would store past 65,504 (inf).
    _patch(monkeypatch, weight)
    x = torch.full((3, cols), 2.0**-10, dtype = torch.float16)
    out = _param(torch.tensor([0.25, 0.25]), cols).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(out, torch.full_like(out, want))


def test_large_fp16_rows_with_scales_above_one_do_not_overflow(monkeypatch):
    # Inputs times scale 2 would cast to inf; the scaled product fits.
    _patch(monkeypatch, 2.0**-10)
    x = torch.full((3, 128), 32768.0, dtype = torch.float16)
    out = _param(torch.tensor([2.0, 2.0])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(out, torch.full_like(out, 8192.0))


def test_zero_scale_and_zero_rows_give_zeros(monkeypatch):
    _patch(monkeypatch)
    x = torch.zeros(3, 128, dtype = torch.float16)
    x[0] = 1
    out = _param(torch.tensor([0.0, 0.5])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(out, torch.zeros_like(out))


def test_bf16_scales_the_input(monkeypatch):
    seen = []
    _patch(monkeypatch, seen = seen)
    x = torch.ones(3, 128, dtype = torch.bfloat16)
    out = _param(torch.tensor([0.25, 0.5])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(seen[0][:, 0], torch.tensor([0.25, 0.5, 0.5], dtype = torch.bfloat16))
    assert torch.equal(out[:, 0], torch.tensor([32.0, 64.0, 64.0], dtype = torch.bfloat16))


def test_unscaled_stack_passes_x_through(monkeypatch):
    seen = []
    _patch(monkeypatch, seen = seen)
    x = torch.randn(3, 128, dtype = torch.float16)
    _param(None).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert seen[0] is x


def test_lift_bounds_decode_the_stack_once_for_both_directions(monkeypatch):
    _patch(monkeypatch)
    ops = gp.gguf_ops()
    decoded = []

    def dequantize(*args, **kwargs):
        decoded.append(1)
        return ops.dequantize(*args, **kwargs)

    patched = type(ops)(**{**vars(ops), "dequantize": dequantize})
    monkeypatch.setattr(gp, "gguf_ops", lambda: patched)
    param = _param(torch.tensor([0.25, 0.5]))
    x = torch.full((3, 128), 2.0**-20, dtype = torch.float16)
    for _ in range(3):
        param.packed_grouped_mm(x, torch.tensor([1, 2]), True)
        param.packed_grouped_mm(x[:, :32], torch.tensor([1, 2]), False)
    assert len(decoded) == 2
    assert torch.equal(param._lift_bounds(True), torch.full((2,), 128.0))
    assert torch.equal(param._lift_bounds(False), torch.full((2,), 32.0))


def test_copying_new_blocks_into_a_stack_drops_its_lift_bounds(monkeypatch):
    _patch(monkeypatch)
    param = _param(torch.tensor([0.25, 0.5]))
    stale = param._lift_bounds(True)
    param.copy_(_param(torch.tensor([1.0, 1.0])))
    assert "_unsloth_lift_bounds" not in param.__dict__
    assert param._lift_bounds(True) is not stale


def _main_scaled_output(param, x, counts, transpose_b):
    # Byte-equality oracle: scaling that widens whole activations.
    rows = torch.repeat_interleave(param.packed_scales, counts)
    w = torch.ones((32, 128))
    w = w.t() if transpose_b else w

    def mm(v):
        return (v.float() @ w).to(v.dtype)

    if x.dtype != torch.float16:
        return mm((x.float() * rows[:, None]).to(x.dtype))
    exponent = torch.frexp(x.float().abs().amax(1) * rows).exponent
    lower = torch.clamp(exponent - 15, min = 0)
    bound = torch.repeat_interleave(param._lift_bounds(transpose_b), counts)
    target = torch.clamp(32768.0 / bound, max = 2.0**-6)
    lift = torch.clamp(exponent - torch.frexp(target).exponent + 1, max = 0)
    p = torch.where(lower > 0, lower, lift)
    post = torch.ldexp(torch.ones_like(rows), p)
    out = mm((x.float() * (rows / post)[:, None]).to(x.dtype))
    return (out.float() * post[:, None]).to(out.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("transpose_b", [True, False])
def test_scaled_rows_match_widened_scaling_bytes(monkeypatch, dtype, transpose_b):
    _patch(monkeypatch)
    torch.manual_seed(0)
    width = 128 if transpose_b else 32
    counts = torch.tensor([5, 3])
    x = (torch.randn(8, width) * torch.logspace(-6, 4, 8)[:, None]).to(dtype)
    x[1, 3], x[6, 0] = 0.0, -0.0
    param = _param(torch.tensor([3e-3, 7.5]))
    got = param.packed_grouped_mm(x, counts, transpose_b)
    want = _main_scaled_output(param, x, counts, transpose_b)
    assert got.dtype == want.dtype and torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_rows_never_widen_the_whole_activation(monkeypatch, dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    x = torch.randn(64, 128, dtype = dtype)
    widened = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if (
                    isinstance(t, torch.Tensor)
                    and t.dtype == torch.float32
                    and t.numel() >= 64 * 32
                ):
                    widened.append(func)
            return out

    def grouped_mm(v, packed, ggml_type, shape, counts, transpose_b):
        return v[:, :32].clone()

    ops = gp.gguf_ops()
    monkeypatch.setattr(
        gp, "gguf_ops", lambda: type(ops)(**{**vars(ops), "grouped_mm": grouped_mm})
    )
    param = _param(torch.tensor([0.25, 0.5]))
    param._unsloth_lift_bounds = {True: torch.full((2,), 128.0), False: torch.full((2,), 32.0)}
    with torch.no_grad(), Count():
        param.packed_grouped_mm(x, torch.tensor([40, 24]), True)
    assert not widened, widened
