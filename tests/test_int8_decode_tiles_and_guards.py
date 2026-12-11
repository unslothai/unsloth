# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Int8 rollout decode: a tile over shared memory falls back for its shape only, tracing / zero-scale guards, 64 bit offsets
and the generic decoder's fingerprint of a retained host master."""

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


class _Function(TorchFunctionMode):
    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        return func(*args, **(kwargs or {}))


class _Dispatch(TorchDispatchMode):
    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        return func(*args, **(kwargs or {}))


def test_tracing_modes_are_detected():
    from unsloth.kernels import int8_decode

    assert not int8_decode._tracing()
    with _Function():
        assert int8_decode._tracing()
    with _Dispatch():
        assert int8_decode._tracing()
    with torch.autograd.forward_ad.dual_level():
        assert int8_decode._tracing()
    seen = []
    torch.jit.trace(lambda x: seen.append(int8_decode._tracing()) or x * 2, torch.ones(2))
    assert seen and seen[0]  # the traced call (jit.trace reruns it to check the trace)
    assert not int8_decode._tracing()


def _int8_lora():
    from unsloth.kernels import int8_decode, int8_lora

    if int8_lora.int8_lora_supported(torch.device("cuda")) is not None:
        pytest.skip(reason = "the int8 LoRA base kernels do not run on this GPU")
    if not int8_decode.device_supported(torch.device("cuda")):
        pytest.skip(reason = "the int8 decode kernel needs an sm_80+ CUDA GPU")
    return int8_lora


def _relative_error(y, X, wq, ws, A, B, scale):
    from unsloth.kernels import int8_lora

    W = int8_lora.dequantize_weight(wq, ws, torch.float32, torch_only = True)
    ref = X.float() @ W.t()
    if A is not None:
        ref += scale * (X.float() @ A.float().t()) @ B.float().t()
    return ((y.float() - ref).norm() / ref.norm()).item()


@cuda
@pytest.mark.parametrize(
    "rows,N,K,rank",
    [
        (32, 9728, 2560, 64),  # one split: 114,688 B of shared memory on sm_89 (101,376 B there)
        (64, 1024, 2560, 256),  # four splits: the reduction needs 131,072 B on sm_89
        (64, 2560, 9728, 128),
        (33, 4096, 4096, 128),
    ],
)
def test_tile_over_shared_memory_falls_back_for_that_shape_only(rows, N, K, rank):
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    torch.manual_seed(0)
    dtype = torch.bfloat16
    layer = torch.nn.Linear(K, N, bias = False, device = "cuda", dtype = dtype)
    layer.weight.requires_grad_(False)
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    X = torch.randn(rows, 1, K, device = "cuda", dtype = dtype)
    A = torch.randn(rank, K, device = "cuda", dtype = dtype) * 0.02
    B = torch.randn(N, rank, device = "cuda", dtype = dtype) * 0.02
    calls = int8_decode.STATS["calls"]
    for _ in range(2):  # the second call reads the cached verdict
        y = int8_decode.decode_linear_for_state(state, X, A, B, 2.0, None)
        if y is not None:
            # A GPU with enough shared memory (A100 / H100) runs it fused.
            assert (
                _relative_error(y.view(rows, N), X.view(rows, K), state.wq, state.ws, A, B, 2.0)
                < 4e-3
            )
    fused = 2 if y is not None else 0
    assert int8_decode.STATS["calls"] == calls + fused
    if y is None:
        assert int8_decode._NO_FIT in int8_decode._PLANS.values()
    # The device keeps the fused path for every shape that fits.
    assert torch.cuda.current_device() not in int8_decode._UNSUPPORTED
    small = torch.nn.Linear(2560, 1024, bias = False, device = "cuda", dtype = dtype)
    small.weight.requires_grad_(False)
    small_state = int8_lora.attach_int8_lora_base(small, offload = True)
    x = torch.randn(8, 1, 2560, device = "cuda", dtype = dtype)
    a = torch.randn(32, 2560, device = "cuda", dtype = dtype) * 0.02
    b = torch.randn(1024, 32, device = "cuda", dtype = dtype) * 0.02
    assert int8_decode.decode_linear_for_state(small_state, x, a, b, 2.0, None) is not None
    assert int8_decode.STATS["calls"] == calls + fused + 1


@cuda
def test_zero_scale_and_tracing_keep_the_dispatched_path():
    int8_lora = _int8_lora()
    from unsloth.kernels import int8_decode

    dtype = torch.bfloat16
    layer = torch.nn.Linear(2560, 1024, bias = False, device = "cuda", dtype = dtype)
    layer.weight.requires_grad_(False)
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    X = torch.randn(4, 1, 2560, device = "cuda", dtype = dtype)
    A = torch.full((16, 2560), float("nan"), device = "cuda", dtype = dtype)
    B = torch.randn(1024, 16, device = "cuda", dtype = dtype)
    calls = int8_decode.STATS["calls"]
    assert int8_decode.decode_linear_for_state(state, X, A, B, 0.0, None) is None
    for mode in (_Function, _Dispatch):
        with mode():
            assert int8_decode.decode_linear_for_state(state, X, None, None, None, None) is None
    assert int8_decode.STATS["calls"] == calls
    assert int8_decode.decode_linear_for_state(state, X, None, None, None, None) is not None


@cuda
def test_weight_rows_past_int32_offsets():
    _int8_lora()
    from unsloth.kernels import int8_decode, int8_lora

    N = K = 49152  # row 43,691 starts past 2**31 bytes
    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip(reason = "needs about 3 GB free")
    torch.manual_seed(0)
    wq = torch.randint(-127, 128, (N, K), device = "cuda", dtype = torch.int8)
    ws = torch.rand(N, device = "cuda", dtype = torch.float32) * 1e-3 + 1e-4
    X = torch.randn(1, K, device = "cuda", dtype = torch.bfloat16)
    y = int8_decode.int8_decode_linear(X, wq, ws).float()
    for r0 in (0, 43_688, N - 8):
        W = int8_lora.dequantize_weight(
            wq[r0 : r0 + 8], ws[r0 : r0 + 8], torch.float32, torch_only = True
        )
        ref = X.float() @ W.t()
        got = y[:, r0 : r0 + 8]
        assert ((got - ref).norm() / ref.norm()).item() < 4e-3, r0


@cuda
def test_generic_fingerprint_exempts_the_retained_host_master(monkeypatch):
    int8_lora = _int8_lora()
    from unsloth.kernels import utils as kernel_utils
    from unsloth.models import _generic_decode_graphs as GG

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(16, 2560, device = "cuda", dtype = torch.bfloat16)
            self.proj = torch.nn.Linear(2560, 1024, bias = False, device = "cuda", dtype = torch.bfloat16)
            self.proj.weight.requires_grad_(False)

    model = _Model()
    state = int8_lora.attach_int8_lora_base(model.proj, offload = True)
    assert model.proj.weight.device.type == "cpu"
    monkeypatch.setattr(kernel_utils, "_INT8_DECODE", False)
    assert GG._fingerprint(model) is None
    # utils imports _int8_decode_mod unconditionally, but _Int8LoRABaseState only with the flag set at import.
    from unsloth.kernels import int8_decode, int8_lora as lora_mod

    monkeypatch.setattr(kernel_utils, "_int8_decode_mod", int8_decode, raising = False)
    monkeypatch.setattr(
        kernel_utils, "_Int8LoRABaseState", lora_mod.Int8LoRABaseState, raising = False
    )
    monkeypatch.setattr(kernel_utils, "_INT8_DECODE", True)
    fingerprint = GG._fingerprint(model)
    assert fingerprint is not None
    assert (state.wq.data_ptr(), state.ws.data_ptr()) in fingerprint
    assert GG._param_devices(model) == {torch.device("cuda", torch.cuda.current_device())}
