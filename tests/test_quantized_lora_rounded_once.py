# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA on row-wise FP8 and INT4 bases: base + LoRA is rounded once, so a small LoRA keeps its effect."""

import pytest
import torch
import unsloth  # noqa: F401
from real_accelerator import has_real_cuda
from unsloth.kernels import fast_lora as FL
from unsloth.kernels import utils as U

E4M3 = torch.float8_e4m3fn
N, K, M = 256, 384, 2048
KINDS = ["row", "block", "tensor", "torchao_row", "torchao_block"]
ROW_KINDS = ["row", "torchao_row"]


@pytest.fixture(autouse = True)
def no_fp8_kernels(monkeypatch):
    # The FP8 backward asks for a Triton kernel unless the card cannot run it.
    from unsloth.kernels import fp8

    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *_a, **_k: True)
    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WORK", 0)  # these layers are small
    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WIDTH", 0)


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
        pytest.skip(reason = "this torchao has no Float8Tensor")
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


def _refuse_addmm_on_fp8(monkeypatch):
    """addmm_ with torchao's FP8 weight: torch refuses its scales on a card."""
    real = FL.addmm_

    def watched(out, a, b, *rest, **kwargs):
        assert not isinstance(b, U.Float8Tensor)
        return real(out, a, b, *rest, **kwargs)

    monkeypatch.setattr(FL, "addmm_", watched)


def _run(W, state, A, B, x, dy):
    x = x.clone().requires_grad_(True)
    y = FL._apply(FL.LoRA_W, x, W, state, A, B, 1.0)
    return (y.detach(), *torch.autograd.grad(y, (x, A, B), dy))


@pytest.mark.parametrize("kind", ROW_KINDS)
def test_small_lora_keeps_its_effect(kind):
    W, state, dense = _base(kind)
    x, dy, A, B = _tensors(dense)
    got = _run(W, state, A, B, x, dy)
    # No GPU here: the base product runs on the dequantized weight, so it equals a 16-bit base bit for bit.
    want = _run(dense, None, A, B, x, dy)
    for a, b in zip((got[0], *got[2:]), (want[0], *want[2:])):
        assert torch.equal(a, b)
    off = _run(W, state, A, torch.zeros_like(B).requires_grad_(True), x, dy)
    change = got[0].float() - off[0].float()
    exact = (x.float() @ A.detach().float().t()) @ B.detach().float().t()
    kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
    assert 0.9 < kept < 1.1


@pytest.mark.parametrize("kind", KINDS)
def test_the_backward_does_not_use_addmm_on_the_fp8_weight(kind, monkeypatch):
    W, state, dense = _base(kind)
    x, dy, A, B = _tensors(dense)
    _refuse_addmm_on_fp8(monkeypatch)
    got = _run(W, state, A, B, x, dy)
    want = dy.float() @ dense.float() + (dy.float() @ B.detach().float()) @ A.detach().float()
    torch.testing.assert_close(got[1].float(), want, rtol = 0.02, atol = 1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_attention_backward(kind, monkeypatch):
    W, state, dense = _base(kind)
    x, dy, A, B = _tensors(dense)

    def grads(w, w_state):
        x_ = x.clone().requires_grad_(True)
        out = FL._apply(FL.LoRA_QKV, x_, *((w, w_state, A, B, 1.0) * 3), False)
        return torch.autograd.grad(out, (x_, A, B), (dy,) * 3)

    want = grads(dense, None)
    _refuse_addmm_on_fp8(monkeypatch)
    for a, b in zip(grads(W, state), want):
        torch.testing.assert_close(a, b, rtol = 0.03, atol = 1e-4)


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
    assert U._lora_fused_ok(W, state, torch.bfloat16, fp8 = True)
    assert not U._lora_fused_ok(W, state, torch.float16, fp8 = True)
    monkeypatch.setattr(U, "LORA_FUSED_PASSES", False)  # GRPO with vLLM: round like vLLM does
    assert not U._lora_fused_ok(W, state, torch.bfloat16, fp8 = True)
    monkeypatch.undo()
    W.input_scale_ub = torch.ones(1)
    assert not U._lora_fused_ok(W, state, torch.bfloat16, fp8 = True)
    del W.input_scale_ub
    assert not U._lora_fused_ok(
        W, state[: N // 2], torch.bfloat16, fp8 = True
    )  # scales of another weight


@pytest.mark.parametrize("kind", ["block", "tensor", "torchao_block"])
def test_block_and_tensor_scales_keep_the_old_order(kind):
    W, state, _ = _base(kind)
    assert not U._lora_fused_ok(W, state, torch.bfloat16, fp8 = True)


def test_decoding_and_short_batches_keep_the_old_order(monkeypatch):
    W, state, dense = _base("row")
    x, _, A, B = (t.detach() for t in _tensors(dense))
    calls = []
    real = U.fp8_linear_add
    monkeypatch.setattr(
        U, "fp8_linear_add", lambda X, *rest: calls.append(X.shape[0]) or real(X, *rest)
    )
    from unsloth.kernels import fp8

    def rows_that_sum_once():
        calls.clear()
        for rows in (1, 17, 64, 65):
            U.matmul_lora(x[0, :rows], W, state, A, B, 1.0, use_global_buffer = False)
        return list(calls)

    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WORK", 65 * N * K)
    assert rows_that_sum_once() == [65]
    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WIDTH", K + 1)
    assert rows_that_sum_once() == []


def test_a_compiled_step_asks_for_no_other_row_count(monkeypatch):
    from unsloth.kernels import fp8

    asked = []
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(fp8, "_fp8_dequant_max_rows", lambda *_: asked.append(1) or 32)
    x = torch.empty(33, K)
    assert fp8._fp8_add_pays(x, N, K) and not asked
    on_gpu = type("OnGpu", (torch.Tensor,), {"is_cuda": True})
    assert fp8._fp8_add_pays(x.as_subclass(on_gpu), N, K)
    assert not fp8._fp8_add_pays(x[:32].as_subclass(on_gpu), N, K) and len(asked) == 2


@pytest.mark.parametrize("kind", ROW_KINDS)
def test_a_compiled_step_sums_once_too(kind):
    W, state, dense = _base(kind)
    x, _, A, B = (t.detach() for t in _tensors(dense))

    def step(x, B):
        return U.matmul_lora(x, W, state, A, B, 0.5, use_global_buffer = False)

    compiled = torch.compile(step, backend = "aot_eager")
    exact = 0.5 * (x[0].float() @ A.float().t()) @ B.float().t()
    change = compiled(x, B)[0].float() - compiled(x, torch.zeros_like(B))[0].float()
    kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
    assert 0.9 < kept < 1.1
    torch.testing.assert_close(compiled(x, B), step(x, B), rtol = 0.01, atol = 0.02)


def test_the_compiled_fp8_product_adds_the_lora_before_the_rounding(monkeypatch):
    # The GPU branch, with the FP8 product replaced by its definition.
    from unsloth.kernels import fp8

    def product(a, b, scale_a, scale_b, out_dtype, use_fast_accum):
        assert out_dtype == torch.float32
        return (a.float() @ b.float()) * scale_a * scale_b

    codes, scale, dense = _base("row")
    x, _, A, B = (t.detach() for t in _tensors(dense))
    x, Bt = x[0], B.t()
    XA = x @ A.t()
    monkeypatch.setattr(torch, "_scaled_mm", product)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(fp8, "_fp8_row_add_kernel_ok", lambda *_: True)
    codes_x, scale_x = fp8._quantize_fp8_per_row(x)
    base = (codes_x.float() @ codes.float().t()) * scale_x * scale.view(1, -1)
    want = (base + (XA @ Bt).float() * 0.5).bfloat16()
    assert torch.equal(fp8.fp8_linear_add(x, codes, scale, XA, Bt, 0.5), want)


@pytest.mark.parametrize("backend", ["fbgemm", "scaled_mm", "tensorwise", "dequant"])
def test_only_a_card_without_an_fp8_gemm_dequantizes(backend, monkeypatch):
    from unsloth.kernels import fp8

    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *_: False)
    monkeypatch.setattr(fp8, "_fp8_rowwise_backend", lambda _: backend)
    monkeypatch.setattr(fp8, "_fp8_tensorwise_wins", lambda *_: True)
    x = torch.empty(4096, K).as_subclass(type("OnGpu", (torch.Tensor,), {"is_cuda": True}))
    assert fp8._fp8_row_add_kernel_ok(x, torch.empty(N, K)) == (backend != "dequant")


@pytest.mark.parametrize("gemm", [False, True])
def test_a_compiled_step_keeps_bf16_under_an_fp16_autocast(gemm, monkeypatch):
    from unsloth.kernels import fp8

    if gemm:  # the GPU branch
        product = lambda a, b, scale_a, scale_b, out_dtype, use_fast_accum: a.float() @ b.float()
        monkeypatch.setattr(torch, "_scaled_mm", product)
        monkeypatch.setattr(fp8, "_fp8_row_add_kernel_ok", lambda *_: True)
    W, state, dense = _base("row")
    x, _, A, B = (t.detach() for t in _tensors(dense))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.autocast("cpu", dtype = torch.float16):
        out = fp8.fp8_linear_add(x[0], W, state, x[0] @ A.t(), B.t(), 0.5)
    assert out.dtype == torch.bfloat16


def test_every_product_of_a_chain_of_layers_sums_once(monkeypatch):
    calls = []
    real = U.fp8_linear_add
    monkeypatch.setattr(U, "fp8_linear_add", lambda X, *a: calls.append(1) or real(X, *a))
    W, state, dense = _base("row")
    x, _, A, B = (t.detach() for t in _tensors(dense))
    amax = W.t().float().mul(state.t()).abs().amax(1, keepdim = True)
    down_scale = (amax / 448).bfloat16().float()
    down = (W.t().float() * state.t() / down_scale).to(E4M3).contiguous()
    up, down = (W, state, A, B, 1.0), (down, down_scale, B.t(), A.t(), 1.0)
    glu = lambda e, g: torch.nn.functional.silu(e) * g
    for layer in range(1, 4):
        q, k, v = FL._apply(FL.LoRA_QKV, x, *up, *up, *up)
        x = x + FL._apply(FL.LoRA_W, q + k + v, *down)
        x = x + FL._apply(FL.LoRA_MLP, x, *up, *up, *down, glu, None)
        assert len(calls) == 7 * layer and x.dtype == torch.bfloat16


@pytest.mark.skipif(
    not (has_real_cuda() and torch.cuda.is_bf16_supported(including_emulation = False)),
    reason = "needs a GPU with bf16",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_on_a_gpu_the_small_lora_is_kept(compiled, monkeypatch):
    from unsloth.kernels import fp8

    monkeypatch.undo()  # the real kernels
    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WORK", 0)
    monkeypatch.setattr(fp8, "_FP8_ADD_MIN_WIDTH", 0)
    codes, scale, dense = _base("row")
    x, _, A, B = (t.detach().cuda() for t in _tensors(dense))
    codes, scale = codes.cuda(), scale.cuda()

    def step(x, B):
        return U.matmul_lora(x, codes, scale, A, B, 0.5, use_global_buffer = False)

    if compiled:
        step = torch.compile(step)
    exact = 0.5 * (x[0].float() @ A.float().t()) @ B.float().t()
    change = step(x, B)[0].float() - step(x, torch.zeros_like(B))[0].float()
    kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
    assert 0.9 < kept < 1.1


def _int4(monkeypatch):
    dense = (torch.randn(N, K, generator = torch.Generator().manual_seed(4)) * 0.02).bfloat16()
    packed = torch.zeros(N, K // 8, dtype = torch.int32)
    state = U.Int4QuantState(None, None, None, (N, K), 4, 32, torch.bfloat16)
    state.training = True
    # The decoder needs a GPU.
    decode = lambda W, qs: dense if W.shape[0] == N else dense.t()
    monkeypatch.setattr(U, "_int4_dequantize_weight", decode)
    return packed, state, dense


def test_small_lora_on_an_int4_base(monkeypatch):
    W, state, dense = _int4(monkeypatch)
    x, dy, A, B = _tensors(dense)
    for a, b in zip(_run(W, state, A, B, x, dy), _run(dense, None, A, B, x, dy)):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0)


def test_int4_outside_training_keeps_its_own_kernel(monkeypatch):
    W, state, _ = _int4(monkeypatch)
    state.training = False
    assert not U._lora_fused_ok(W, state, torch.bfloat16, fp8 = True)
