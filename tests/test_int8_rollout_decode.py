# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import math
import types

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")


def _int8_lora():
    from unsloth.kernels import int8_lora

    why = int8_lora.int8_lora_supported(torch.device("cuda"))
    if why is not None:
        pytest.skip(reason = f"the int8 LoRA base kernels do not run on this GPU: {why}")
    from unsloth.kernels import int8_decode

    if not int8_decode.device_supported(torch.device("cuda")):
        pytest.skip(
            reason = "the int8 decode kernel needs an sm_80+ CUDA GPU (sm_75 keeps the detach)"
        )
    return int8_lora


def _dtype(device = "cuda"):
    # sm_75 has no bf16 tensor cores: a T4 rollout decodes in fp16.
    return torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float16


def _reference(
    X,
    wq,
    ws,
    A = None,
    B = None,
    scale = 1.0,
):
    from unsloth.kernels import int8_lora

    W = int8_lora.dequantize_weight(wq, ws, torch.float32, torch_only = True)
    y = X.float() @ W.t()
    if A is not None:
        y += scale * (X.float() @ A.float().t()) @ B.float().t()
    return y


@cuda
@pytest.mark.parametrize("rows", [1, 8, 16, 33])
@pytest.mark.parametrize("shape", [(1024, 2560), (2560, 9728), (9728, 2560)])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("split", [None, (64, 4, 1, 3), (64, 4, 4, 3)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_int8_decode_linear_matches_dequantized_weight(rows, shape, lora, split, dtype):
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    torch.manual_seed(0)
    N, K = shape
    W = torch.randn(N, K, device = "cuda", dtype = dtype) * 0.02
    wq, ws = int8_lora.quantize_weight(W)
    X = torch.randn(rows, K, device = "cuda", dtype = dtype)
    A = B = None
    if lora:
        A = torch.randn(32, K, device = "cuda", dtype = dtype) * 0.02
        B = torch.randn(N, 32, device = "cuda", dtype = dtype) * 0.02
    y = int8_decode.int8_decode_linear(X, wq, ws, A, B, 2.0, config = split).float()
    ref = _reference(X, wq, ws, A, B, 2.0)
    # bf16 output rounding plus TF32 products: well under the int8 weight rounding itself (~1e-2).
    assert ((y - ref).norm() / ref.norm()).item() < 4e-3
    full = (X.float() @ W.float().t()) + (
        2.0 * (X.float() @ A.float().t()) @ B.float().t() if lora else 0
    )
    assert ((y - full).norm() / full.norm()).item() < 3e-2


@cuda
@pytest.mark.parametrize("N", [160, 256])
@pytest.mark.parametrize("rank", [8, 16, 64])
@pytest.mark.parametrize("split", [2, 4])
def test_split_k_lora_partial_written_by_its_own_program(monkeypatch, N, rank, split):
    # The split-K X @ A^T partial comes from one extra program per split; a NaN workspace shows a missing one.
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    empty = torch.empty

    def nan_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        return t.fill_(float("nan")) if t.dtype == torch.float32 else t

    monkeypatch.setattr(int8_decode.torch, "empty", nan_empty)
    dtype = _dtype()
    torch.manual_seed(0)
    K = 1024
    wq, ws = int8_lora.quantize_weight(torch.randn(N, K, device = "cuda", dtype = dtype) * 0.02)
    X = torch.randn(8, K, device = "cuda", dtype = dtype)
    A = torch.randn(rank, K, device = "cuda", dtype = dtype) * 0.02
    B = torch.randn(N, rank, device = "cuda", dtype = dtype) * 0.02
    y = int8_decode.int8_decode_linear(X, wq, ws, A, B, 2.0, config = (64, 4, split, 3)).float()
    ref = _reference(X, wq, ws, A, B, 2.0)
    assert torch.isfinite(y).all()
    assert ((y - ref).norm() / ref.norm()).item() < 4e-3


@cuda
def test_decode_linear_for_state_writes_out_and_rejects():
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    layer = torch.nn.Linear(2560, 1024, bias = False, device = "cuda", dtype = _dtype())
    layer.weight.requires_grad_(False)
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    X = torch.randn(8, 1, 2560, device = "cuda", dtype = _dtype())
    out = torch.empty(8, 1, 1024, device = "cuda", dtype = _dtype())
    # Disabled adapters: no LoRA weights and no scale (None).
    got = int8_decode.decode_linear_for_state(state, X, None, None, None, out)
    assert got is out
    ref = _reference(X.view(8, 2560), state.wq, state.ws)
    assert ((out.view(8, 1024).float() - ref).norm() / ref.norm()).item() < 4e-3
    assert (
        int8_decode.decode_linear_for_state(state, X.view(1, 8, 2560), None, None, 1.0, None)
        is None
    )
    assert int8_decode.decode_linear_for_state(state, X.float(), None, None, 1.0, None) is None


class _FakeState:
    pass


def test_rollout_decode_gate(monkeypatch):
    from unsloth.kernels import int8_decode, int8_lora
    from unsloth.models import float8_training

    class _Module(torch.nn.Module):
        pass

    def base(state):
        m = _Module()
        m.__dict__["_unsloth_fp8_lora"] = state
        return m

    from unsloth.kernels import utils as kernel_utils

    state = int8_lora.Int8LoRABaseState.__new__(int8_lora.Int8LoRABaseState)
    state.offloaded = True
    state.wq = types.SimpleNamespace(
        is_cuda = True,
        device = torch.device("cuda", 0),
        shape = (1024, 2560),
        dim = lambda: 2,
        stride = lambda dim: (2560, 1)[dim],
    )
    monkeypatch.setattr(int8_decode, "triton", object())
    monkeypatch.setattr(int8_decode, "_capability_ok", lambda index: True)
    # Retention follows the import-time flag, not a later env change.
    monkeypatch.setattr(kernel_utils, "_INT8_DECODE", False)
    monkeypatch.setenv("UNSLOTH_INT8_ROLLOUT_DECODE", "1")
    assert int8_decode.enabled()
    assert not float8_training._int8_rollout_decode((base(state),))
    monkeypatch.setattr(kernel_utils, "_INT8_DECODE", True)
    assert float8_training._int8_rollout_decode((base(state),))
    state.wq.shape = (1024, 2600)
    assert not float8_training._int8_rollout_decode((base(state),))
    state.wq.shape = (1024, 2560)
    assert not float8_training._int8_rollout_decode(())
    assert not float8_training._int8_rollout_decode((base(state), base(_FakeState())))
    state.offloaded = False
    assert not float8_training._int8_rollout_decode((base(state),))
    state.offloaded = True
    state.wq = None
    assert not float8_training._int8_rollout_decode((base(state),))


def test_hadamard_matches_int8_lora():
    from unsloth.kernels import int8_decode, int8_lora

    h = int8_decode._hadamard(torch.device("cpu"), torch.float32)
    assert torch.equal(h, int8_lora._hadamard_pm1(torch.device("cpu"), torch.float32))
    assert torch.allclose(h @ h.t(), torch.eye(128) * 128)
    assert math.isclose(int8_decode.GROUP, int8_lora.GROUP)


@cuda
def test_int8_decode_on_a_second_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip(reason = "needs two CUDA devices")
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    device = torch.device("cuda:1")
    if int8_lora.int8_lora_supported(device) is not None:
        pytest.skip(reason = "the int8 LoRA base kernels do not run on the second GPU")
    torch.manual_seed(0)
    dtype = _dtype(device)
    W = torch.randn(1024, 2560, device = device, dtype = dtype) * 0.02
    wq, ws = int8_lora.quantize_weight(W)
    X = torch.randn(8, 2560, device = device, dtype = dtype)
    A = torch.randn(32, 2560, device = device, dtype = dtype) * 0.02
    B = torch.randn(1024, 32, device = device, dtype = dtype) * 0.02
    for split in (None, (64, 4, 4, 3)):
        with torch.cuda.device(0):
            y = int8_decode.int8_decode_linear(X, wq, ws, A, B, 2.0, config = split)
        torch.cuda.synchronize(device)
        ref = _reference(X, wq, ws, A, B, 2.0)
        assert y.device == device
        assert ((y.float() - ref).norm() / ref.norm()).item() < 4e-3


def test_device_supported_needs_sm80(monkeypatch):
    from unsloth.kernels import int8_decode

    monkeypatch.setattr(int8_decode, "triton", object())
    monkeypatch.setattr(torch.version, "hip", None)
    # A ROCm wheel's +rocm version tag would still read as ROCm; decide by the patched hip alone.
    monkeypatch.setattr(
        int8_decode, "is_rocm_torch", lambda torch_mod = None: bool(torch.version.hip)
    )
    for cap, ok in (((7, 5), False), ((8, 0), True), ((8, 9), True), ((12, 0), True)):
        int8_decode._capability_ok.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index, cap = cap: cap)
        assert int8_decode.device_supported(torch.device("cuda", 0)) is ok
    int8_decode._capability_ok.cache_clear()
    monkeypatch.setattr(torch.version, "hip", "6.4")
    assert not int8_decode.device_supported(torch.device("cuda", 0))
    assert not int8_decode.device_supported(torch.device("cpu"))
    int8_decode._capability_ok.cache_clear()


def test_launch_errors_are_the_triton_classes_a_failed_launch_raises():
    # The fallback catches exactly these; a release missing one keeps the others.
    pytest.importorskip("triton")
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources

    from unsloth.kernels import int8_decode

    assert int8_decode._launch_errors() == (OutOfResources, CompilationError)
    assert int8_decode._LAUNCH_ERRORS == (OutOfResources, CompilationError)
