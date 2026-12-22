# SPDX-License-Identifier: AGPL-3.0-only
"""torch 2.16's C++ fake tensors (CPP_FAKETENSOR=1) are plain torch.Tensor objects, so type() checks miss them:
a raw Triton launch on one raises, and a cached one breaks every later real call."""

import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("unsloth")

if not hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    pytest.skip("needs torch 2.16's C++ FakeTensorMode", allow_module_level = True)

from torch._subclasses.fake_tensor import FakeTensorMode

import unsloth.kernels.fp8 as fp8
import unsloth.kernels.moe.grouped_gemm.interface as interface
import unsloth.kernels.utils as utils


@pytest.fixture(params = [False, True], ids = ["python", "cpp"])
def fake_mode(request, monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "use_cpp_fake_tensor", request.param)
    mode = FakeTensorMode()
    assert (type(mode).__name__ == "CppFakeTensorMode") == request.param
    return mode


def test_fake_tensors_are_declined(fake_mode):
    real = torch.ones(4, 8)
    fake = fake_mode.from_tensor(real)
    assert interface._is_tracing(real, fake)
    assert utils._shim_rows_declined(fake)
    assert utils._shim_weight_declined(fake)
    assert not interface._is_tracing(real)
    assert not utils._shim_rows_declined(real)
    assert not utils._shim_weight_declined(real)
    assert not utils._shim_weight_declined(torch.nn.Parameter(real))


def test_fp8_constants_never_cache_a_fake(fake_mode, monkeypatch):
    monkeypatch.setattr(fp8, "_FP8_UNIT_SCALE_CACHE", {})
    monkeypatch.setattr(fp8, "_SCALED_MM_FP16_ZERO_BIAS", True)
    monkeypatch.setattr(fp8, "_SCALED_MM_FP16_ZERO_BIAS_CACHE", {})
    weight, x = torch.zeros(4, 8), torch.zeros(2, 8, dtype = torch.float16)
    with fake_mode:
        fp8._fp8_unit_scale(torch.device("cpu"))
        fp8._scaled_mm_fp16_bias(x, weight)
    assert not fp8._FP8_UNIT_SCALE_CACHE and not fp8._SCALED_MM_FP16_ZERO_BIAS_CACHE
    assert fp8._fp8_unit_scale(torch.device("cpu")).item() == 1.0
    assert fp8._FP8_UNIT_SCALE_CACHE
