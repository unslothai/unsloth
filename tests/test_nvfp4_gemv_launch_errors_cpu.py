# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
# CPU only: the decode GEMV's launch-error routing, with the Triton launch replaced by an injected error.
import contextlib
import os

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def N(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4

    monkeypatch.setattr(nvfp4, "_GEMV_BROKEN", set())
    monkeypatch.setattr(nvfp4, "_gemv_config", lambda M, device: (2, 4, 512, 2))
    monkeypatch.setattr(nvfp4, "_fp8_triton_device_context", lambda t: contextlib.nullcontext())
    return nvfp4


def _launch_raising(message):
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError(message)

            return launch

    return Kernel()


def _operands():
    X = torch.randn(2, 256, dtype = torch.float16)
    packed = torch.zeros((128, 128), dtype = torch.uint8)
    scale = torch.ones((128, 16), dtype = torch.float32)
    return X, packed, scale, torch.ones(1)


@pytest.mark.parametrize(
    "message",
    [
        "Triton Error [CUDA]: too many resources requested for launch",
        "Triton Error [CUDA]: no kernel image is available for execution on the device",
        "Triton Error [CUDA]: a PTX JIT compilation failed",
        "Triton Error [CUDA]: the provided PTX was compiled with an unsupported toolchain.",
        "out of resources",
    ],
)
def test_launch_refused_before_running_keeps_the_previous_route(N, monkeypatch, message):
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", _launch_raising(message))
    assert N._nvfp4_matmul_fwd_gemv(*_operands()) is None
    assert len(N._GEMV_BROKEN) == 1


@pytest.mark.parametrize(
    "message",
    [
        "Triton Error [CUDA]: out of memory",
        "Triton Error [CUDA]: an illegal memory access was encountered",
        "Triton Error [CUDA]: unspecified launch failure",
        "CUDA error: misaligned address",
    ],
)
def test_driver_fault_or_out_of_memory_is_raised_not_remembered(N, monkeypatch, message):
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", _launch_raising(message))
    with pytest.raises(
        RuntimeError, match = message.split(":")[0].replace("[", r"\[").replace("]", r"\]")
    ):
        N._nvfp4_matmul_fwd_gemv(*_operands())
    assert not N._GEMV_BROKEN


def _spark_default(N, monkeypatch):
    # RTX Spark (sm_121) with every NVFP4 override unset.
    for name in ("UNSLOTH_NVFP4_GEMV", "UNSLOTH_NVFP4_FUSED", "UNSLOTH_NVFP4_FUSED_MAX_ROWS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(N, "_GEMV_ENV", None)
    monkeypatch.setattr(N, "_IS_HIP", False)
    monkeypatch.setattr(N, "_GEMV_OLD_TRITON", False)
    monkeypatch.setattr(N, "_old_triton_pre_sm80", lambda X: False)
    monkeypatch.setattr(N, "_device_capability", lambda index: (12, 1))
    monkeypatch.setattr(N, "_FUSED_ENV", None)


def _fake_cuda_operands(rows):
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode(allow_non_fake_inputs = True)
    with mode:
        X = torch.empty((rows, 512), dtype = torch.bfloat16, device = "cuda")
        packed = torch.empty((128, 256), dtype = torch.uint8, device = "cuda")
        scale = torch.empty((128, 32), dtype = torch.float8_e4m3fn, device = "cuda")
        global_scale = torch.empty((1,), dtype = torch.float32, device = "cuda")
    return X, packed, scale, global_scale


def test_fake_tensors_never_reach_the_raw_launch(N, monkeypatch):
    # make_fx(..., tracing_mode = "fake") over the default sm_121 route: the dispatched dense route, not the raw
    # launch, whose pointer rejection would otherwise disable the tile for the rest of the process.
    _spark_default(N, monkeypatch)
    try:
        operands = _fake_cuda_operands(2)
    except Exception as error:
        pytest.skip(f"fake CUDA tensors unavailable: {error!r}")
    assert N._gemv_ok(*operands) is False
    assert not N._GEMV_BROKEN


@pytest.mark.parametrize("rows, gemv", [(r, True) for r in range(1, 9)] + [(9, False)])
def test_spark_default_route_takes_the_gemv_to_8_rows(N, monkeypatch, rows, gemv):
    # Fixed expectation, not read from the routing tables: sm_121 defaults to the GEMV for 1 to 8 rows.
    _spark_default(N, monkeypatch)
    monkeypatch.setattr(N, "_gemv_declined", lambda *args: False, raising = False)
    try:
        operands = _fake_cuda_operands(rows)
    except Exception as error:
        pytest.skip(f"fake CUDA tensors unavailable: {error!r}")
    assert N._gemv_ok(*operands) is gemv


def test_declined_only_for_tensors_without_a_real_pointer(N):
    from torch._subclasses.fake_tensor import FakeTensorMode

    X, packed, scale, global_scale = (
        torch.empty(2, 4),
        torch.empty(4, 2),
        torch.empty(4, 1),
        torch.empty(1),
    )
    assert not N._gemv_declined(
        X, torch.nn.Parameter(packed, requires_grad = False), scale, global_scale
    )
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(scale)
    assert N._gemv_declined(X, packed, fake, global_scale)
    assert torch.func.vmap(lambda g: torch.tensor(N._gemv_declined(X, packed, scale, g)))(
        global_scale[None]
    )
