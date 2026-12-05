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
    # The kernel never ran and the context is healthy: fall back for this tile, as a Triton compile error does.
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
