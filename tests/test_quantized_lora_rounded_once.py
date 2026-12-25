# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA on FP8, NVFP4, MXFP4 and INT4 bases: base + LoRA is rounded once, so a small LoRA keeps its effect."""

import pytest
import torch
import unsloth  # noqa: F401
from unsloth.kernels import fast_lora as FL
from unsloth.kernels import utils as U

E4M3 = torch.float8_e4m3fn
N, K, M = 256, 384, 2048
KINDS = ["row", "block", "tensor", "torchao_row", "torchao_block"]


def _quantize(w, kind):
    if kind.endswith("row"):
        amax = w.abs().amax(1, keepdim = True)
    elif kind == "tensor":
        amax = w.abs().amax().view(1, 1)
    else:
        amax = w.view(N // 128, 128, K // 128, 128).abs().amax((1, 3))
    # Scales bf16 holds exactly: the dequantize routes do not all round them alike.
    scale = (amax / 448).to(torch.bfloat16).float()
    full = scale
    if kind.endswith("block"):
        full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (w / full).to(E4M3), scale


def _base(kind, seed = 0):
    """(weight, quant state) as the LoRA kernels get them, and the same weight in 16 bit."""
    w = torch.randn(N, K, generator = torch.Generator().manual_seed(seed)) * 0.02
    codes, scale = _quantize(w, kind)
    if not kind.startswith("torchao"):
        dense = U.fast_dequantize(codes, scale, dtype = torch.bfloat16)
        return codes, scale, dense
    if U.Float8Tensor is type(None):
        pytest.skip("this torchao has no Float8Tensor")
    row = kind == "torchao_row"
    kwargs = torch.ones(1)  # any value: only "is the activation quantized" is read here
    base = U.Float8Tensor(
        codes, scale, block_size = [1, K] if row else [128, 128], mm_config = None,
        act_quant_kwargs = kwargs, dtype = torch.bfloat16,
    )  # fmt: skip
    return base, None, base.dequantize()


def _tensors(dense, seed = 1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, M, K, generator = g).to(torch.bfloat16)
    dy = (torch.randn(1, M, N, generator = g) * 1e-3).to(torch.bfloat16)
    A, B = torch.randn(8, K, generator = g), torch.randn(N, 8, generator = g)
    # LoRA product at 0.02% of the weight's norm: under half a bf16 step of the base output.
    B *= 0.0002 * dense.float().norm() / (B @ A).norm()
    return x, dy, *(t.to(torch.bfloat16).requires_grad_(True) for t in (A, B))


def _run(W, state, A, B, x, dy):
    x = x.clone().requires_grad_(True)
    y = FL._apply(FL.LoRA_W, x, W, state, A, B, 1.0)
    return (y.detach(), *torch.autograd.grad(y, (x, A, B), dy))


@pytest.mark.parametrize("kind", KINDS)
def test_small_lora_keeps_its_effect(kind):
    W, state, dense = _base(kind)
    x, dy, A, B = _tensors(dense)
    got = _run(W, state, A, B, x, dy)
    # No GPU here: the base product runs on the dequantized weight, so it equals a 16-bit base bit for bit.
    for a, b in zip(got, _run(dense, None, A, B, x, dy)):
        assert torch.equal(a, b)
    off = _run(W, state, A, torch.zeros_like(B).requires_grad_(True), x, dy)
    a, b = A.detach().float(), B.detach().float()
    for change, exact in (
        (got[0].float() - off[0].float(), (x.float() @ a.t()) @ b.t()),
        (got[1].float() - off[1].float(), (dy.float() @ b) @ a),
    ):
        kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
        assert 0.9 < kept < 1.1


@pytest.mark.parametrize("kind", KINDS)
def test_mlp_backward_through_the_down_projection(kind):
    # dY @ down weight reads the transposed weight: square grids and row scales must not be mixed up.
    W, state, dense = _base(kind)
    x, dy, A, B = _tensors(dense)
    got = U.matmul_lora(
        dy[0],
        W.t() if state is None else dense.t(),
        None,
        B.t(),
        A.t(),
        1.0,
        use_global_buffer = False,
    )
    want = U.matmul_lora(dy[0], dense.t(), None, B.t(), A.t(), 1.0, use_global_buffer = False)
    torch.testing.assert_close(got, want, rtol = 0.01, atol = 1e-6)


def test_what_keeps_the_old_order(monkeypatch):
    W, state, _ = _base("row")
    assert U._lora_fused_ok(W, state, torch.bfloat16)
    assert not U._lora_fused_ok(W, state, torch.float16)
    monkeypatch.setattr(U, "LORA_FUSED_PASSES", False)  # GRPO with vLLM: round like vLLM does
    assert not U._lora_fused_ok(W, state, torch.bfloat16)
    monkeypatch.undo()
    W.input_scale_ub = torch.ones(1)
    assert not U._lora_fused_ok(W, state, torch.bfloat16)
    del W.input_scale_ub
    assert not U._lora_fused_ok(W, state[: N // 2], torch.bfloat16)  # scales of another weight


def test_block_and_row_kernels_get_float32_sums(monkeypatch):
    # The GPU branch, with its two kernels replaced by their definition.
    from unsloth.kernels import fp8, fp8_lora

    seen = []

    def block_mm(codes, weight, x_scale, scale, block, output_dtype):
        seen.append(output_dtype)
        x = codes.float() * x_scale.repeat_interleave(128, 1)
        w = weight.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return (x @ w.t()).to(output_dtype)

    def quant(x, block):
        scale = x.float().view(M, -1, block).abs().amax(-1) / 448
        return (x.float() / scale.repeat_interleave(block, 1)).to(E4M3), scale

    monkeypatch.setattr(fp8, "fp8_block_matmul", block_mm)
    monkeypatch.setattr(fp8, "act_quant", quant)
    monkeypatch.setattr(fp8, "_fp8_device_lacks_mma", lambda device: False)

    class OnGpu(torch.Tensor):
        is_cuda = True

    codes, scale, _ = _base("block")
    x, _, A, B = _tensors(codes)
    delta = (x[0] @ A.t() @ B.t()).detach()
    codes_x, scale_x = quant(x[0], 128)
    exact = block_mm(codes_x, codes, scale_x, scale, None, torch.float32) + delta.float()
    seen.clear()
    monkeypatch.setattr(fp8_lora, "triton", None)
    out = fp8.fp8_linear_add(x[0].as_subclass(OnGpu), codes, scale, delta)
    assert seen == [torch.float32]
    assert torch.equal(out.as_subclass(torch.Tensor), exact.to(torch.bfloat16))


def _mxfp4(monkeypatch):
    from unsloth.models import mxfp4_compressed_linear as MX

    g = torch.Generator().manual_seed(3)
    packed = torch.randint(0, 256, (N, K // 2), dtype = torch.uint8, generator = g)
    scale = torch.randint(118, 122, (N, K // 32), dtype = torch.uint8, generator = g)
    state = MX.Mxfp4PackedState(packed, scale, torch.bfloat16)
    return packed, state, state.dequantize()


def _int4(monkeypatch):
    dense = (torch.randn(N, K, generator = torch.Generator().manual_seed(4)) * 0.02).bfloat16()
    packed = torch.zeros(N, K // 8, dtype = torch.int32)
    state = U.Int4QuantState(None, None, None, (N, K), 4, 32, torch.bfloat16)
    state.training = True
    # The decoder needs a GPU.
    decode = lambda W, qs: dense if W.shape[0] == N else dense.t()
    monkeypatch.setattr(U, "_int4_dequantize_weight", decode)
    return packed, state, dense


@pytest.mark.parametrize("make", [_mxfp4, _int4])
def test_small_lora_on_a_4bit_base(make, monkeypatch):
    W, state, dense = make(monkeypatch)
    x, dy, A, B = _tensors(dense)
    for a, b in zip(_run(W, state, A, B, x, dy), _run(dense, None, A, B, x, dy)):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0)


def test_int4_outside_training_keeps_its_own_kernel(monkeypatch):
    W, state, _ = _int4(monkeypatch)
    state.training = False
    assert not U._lora_fused_ok(W, state, torch.bfloat16)


def test_mxfp4_without_room_for_the_16bit_weight(monkeypatch):
    from unsloth.models import mxfp4_compressed_linear as MX

    W, state, dense = _mxfp4(monkeypatch)
    x, _, A, B = _tensors(dense)

    def no_room(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(MX, "dequantize_mxfp4_packed", no_room)
    chunked = lambda X, packed, scale, transpose: X @ (dense if transpose else dense.t())
    monkeypatch.setattr(MX, "mxfp4_packed_matmul", chunked)
    xa = (x[0] @ A.t()).detach()
    got = state.lora_first(x[0], W, xa, B.detach().t(), 1.0)
    want = (x[0] @ dense.t()) + (xa @ B.detach().t())
    assert torch.equal(got, want)


def test_nvfp4_compiled_forward_rounds_once(monkeypatch):
    from unsloth.kernels import nvfp4 as NV

    g = torch.Generator().manual_seed(5)
    packed = torch.randint(0, 256, (N, K // 2), dtype = torch.uint8, generator = g)
    scale = torch.rand(N, K // 16, generator = g) + 0.5
    state = U.NVFP4QuantState(scale, torch.tensor([64.0]), (N, K))
    dense = NV.nvfp4_dequantize(packed, state.scale, state.global_scale)
    x, _, A, B = _tensors(dense)
    want = U.matmul_lora(x, dense, None, A, B, 1.0, use_global_buffer = False)
    # The compiled forward's route, run eagerly.
    monkeypatch.setattr(U, "_is_compiling", lambda: True)
    got = U.matmul_lora(x, packed, state, A, B, 1.0, use_global_buffer = False)
    assert torch.equal(got, want)
