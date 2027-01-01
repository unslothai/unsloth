# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    if hasattr(torch.jit, "trace"):  # removed in torch 2.16
        seen = []
        torch.jit.trace(lambda x: seen.append(int8_decode._tracing()) or x * 2, torch.ones(2))
        assert seen and seen[0]  # jit.trace reruns the call to check the trace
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
    for _ in range(2):
        y = int8_decode.decode_linear_for_state(state, X, A, B, 2.0, None)
        if y is not None:
            assert (
                _relative_error(y.view(rows, N), X.view(rows, K), state.wq, state.ws, A, B, 2.0)
                < 4e-3
            )
    fused = 2 if y is not None else 0
    assert int8_decode.STATS["calls"] == calls + fused
    if y is None:
        assert int8_decode._NO_FIT in int8_decode._PLANS.values()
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
    for mode in (_Function, _Dispatch):
        with mode():
            assert int8_decode.decode_linear_for_state(state, X, None, None, None, None) is None
    assert int8_decode.STATS["calls"] == calls
    base = int8_decode.decode_linear_for_state(state, X, None, None, None, None)
    assert base is not None
    # A zero-scale adapter (NaN operands here) takes the weight-only path.
    assert torch.equal(int8_decode.decode_linear_for_state(state, X, A, B, 0.0, None), base)
    assert int8_decode.STATS["calls"] == calls + 2


class _CudaOperand:
    # A CPU tensor reporting a CUDA device, so host dispatch runs without a GPU.
    device = torch.device("cuda", 0)
    is_cuda = True

    def __init__(self, t):
        self.cpu = t

    def __getattr__(self, name):
        return getattr(self.cpu, name)


def test_zero_scale_adapter_keeps_the_weight_only_base(monkeypatch):
    from types import SimpleNamespace

    from unsloth.kernels import int8_decode

    if int8_decode.triton is None:
        pytest.skip(
            reason = "int8_decode is off without triton: decode_linear_for_state always returns None"
        )
    N, K = 1024, 2560
    cuda0 = torch.device("cuda", 0)
    wq = SimpleNamespace(device = cuda0, is_cuda = True, shape = (N, K), stride = lambda d: (K, 1)[d])
    state = SimpleNamespace(wq = wq, ws = None)
    launched = []

    def launch(
        x,
        q,
        s,
        a = None,
        b = None,
        scale = 1.0,
        out = None,
        config = None,
    ):
        launched.append((a, b))
        return torch.zeros(x.shape[0], N, dtype = x.dtype)

    monkeypatch.setattr(int8_decode, "_plain", lambda t: True)
    monkeypatch.setattr(int8_decode, "_capability_ok", lambda index: True)
    monkeypatch.setattr(int8_decode, "int8_decode_linear", launch)
    X = _CudaOperand(torch.randn(4, 1, K, dtype = torch.bfloat16))
    A = torch.full((16, K), float("nan"), dtype = torch.bfloat16)
    B = torch.randn(N, 16, dtype = torch.bfloat16)
    with torch.no_grad():
        base = int8_decode.decode_linear_for_state(state, X, None, None, None, None)
        zero = int8_decode.decode_linear_for_state(state, X, A, B, 0.0, None)
        active = int8_decode.decode_linear_for_state(state, X, A, B, 2.0, None)
    assert base is not None and zero is not None and active is not None
    assert launched[0] == (None, None) and launched[1] == (None, None)
    assert launched[2][0] is A and launched[2][1] is B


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
    # utils imports _Int8LoRABaseState only with the flag set at import.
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


@cuda
def test_decode_linear_rejects_invalid_ws(monkeypatch):
    from types import SimpleNamespace

    from unsloth.kernels import int8_decode

    if int8_decode.triton is None:
        pytest.skip(reason = "int8_decode is off without triton")
    N, K = 1024, 2560
    device = torch.device("cuda", torch.cuda.current_device())
    wq = torch.zeros((N, K), device = device, dtype = torch.int8)
    launched = []

    def launch(
        x,
        q,
        s,
        a = None,
        b = None,
        scale = 1.0,
        out = None,
        config = None,
    ):
        launched.append(s)
        return torch.zeros(x.shape[0], N, device = device, dtype = x.dtype)

    monkeypatch.setattr(int8_decode, "int8_decode_linear", launch)
    X = torch.randn(4, 1, K, device = device, dtype = torch.bfloat16)
    valid_ws = torch.ones(N, device = device, dtype = torch.float32)
    bad_cases = [
        "not-a-tensor",
        torch.ones(N, 1, device = device, dtype = torch.float32),
        torch.ones(N - 1, device = device, dtype = torch.float32),
        torch.ones(N, 2, device = device, dtype = torch.float32)[:, 0],
        torch.ones(N, dtype = torch.float32),
        torch.ones(N, device = device, dtype = torch.float64),
    ]
    with torch.no_grad():
        assert (
            int8_decode.decode_linear_for_state(
                SimpleNamespace(wq = wq, ws = None), X, None, None, None, None
            )
            is not None
        )
        assert (
            int8_decode.decode_linear_for_state(
                SimpleNamespace(wq = wq, ws = valid_ws), X, None, None, None, None
            )
            is not None
        )
        for ws in bad_cases:
            before = int8_decode.STATS["rejected"]
            assert (
                int8_decode.decode_linear_for_state(
                    SimpleNamespace(wq = wq, ws = ws), X, None, None, None, None
                )
                is None
            )
            assert int8_decode.STATS["rejected"] == before + 1
    assert len(launched) == 2


@cuda
def test_decode_linear_rejects_strided_ws_on_gpu():
    int8_lora = _int8_lora()
    from types import SimpleNamespace
    from unsloth.kernels import int8_decode

    dtype = torch.bfloat16
    layer = torch.nn.Linear(2560, 1024, bias = False, device = "cuda", dtype = dtype)
    layer.weight.requires_grad_(False)
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    X = torch.randn(4, 1, 2560, device = "cuda", dtype = dtype)
    strided_ws = torch.stack((state.ws, state.ws), 1)[:, 0]
    bad = SimpleNamespace(wq = state.wq, ws = strided_ws)
    calls = int8_decode.STATS["calls"]
    assert int8_decode.decode_linear_for_state(bad, X, None, None, None, None) is None
    assert int8_decode.STATS["calls"] == calls
