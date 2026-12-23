# SPDX-License-Identifier: AGPL-3.0-only
"""torch 2.16's C++ fake tensors (CPP_FAKETENSOR=1) are plain torch.Tensor objects, so type() checks miss them:
a raw Triton launch on one raises, and a cached one breaks every later real call."""

import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("unsloth")

if not hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    pytest.skip(reason = "needs torch 2.16's C++ FakeTensorMode", allow_module_level = True)

from torch._subclasses.fake_tensor import FakeTensorMode

import unsloth.kernels.fp8 as fp8
import unsloth.kernels.inkling2_residual as residual
import unsloth.kernels.int8_decode as int8_decode
import unsloth.kernels.moe.grouped_gemm.interface as interface
import unsloth.kernels.nvfp4 as nvfp4
import unsloth.kernels.nvfp4_amax_cache as amax_cache
import unsloth.kernels.rocm_skinny_linear as skinny
import unsloth.kernels.utils as utils
import unsloth.models.deepseek_v41.indexer_score as indexer

DECLINES = {
    "grouped_gemm": interface._is_tracing,
    "rows": utils._shim_rows_declined,
    "weight": utils._shim_weight_declined,
    "nvfp4": nvfp4._raw_launch_declined,
    "nvfp4_second_operand": lambda x: nvfp4._raw_launch_declined(torch.ones(1), x),
    "nvfp4_backward": nvfp4._fake_or_dispatched,
    "int8_decode": lambda x: not int8_decode._plain(x),
}
MODE_CHECKS = {
    "rows": lambda: utils._shim_rows_declined(REAL),
    "nvfp4": nvfp4._raw_launch_declined,
    "nvfp4_backward": nvfp4._fake_or_dispatched,
    "nvfp4_amax": lambda: amax_cache._declined(REAL),
    "int8_decode": int8_decode._tracing,
    "skinny_decode": skinny._dispatch_depth,
    "indexer_score": indexer._tracing,
}
REAL = torch.ones(4, 8)


@pytest.fixture(params = [False, True], ids = ["python", "cpp"])
def fake_mode(request, monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "use_cpp_fake_tensor", request.param)
    mode = FakeTensorMode()
    assert (type(mode).__name__ == "CppFakeTensorMode") == request.param
    return mode


@pytest.mark.parametrize("gate", DECLINES)
def test_fake_tensors_are_declined(fake_mode, gate):
    declined = DECLINES[gate]
    assert declined(fake_mode.from_tensor(REAL))
    assert not declined(REAL)
    if gate not in ("rows", "int8_decode"):  # these take activations, never a Parameter
        assert declined(fake_mode.from_tensor(torch.nn.Parameter(REAL)))
        assert not declined(torch.nn.Parameter(REAL))


@pytest.mark.parametrize("check", MODE_CHECKS)
def test_an_active_fake_mode_is_seen(fake_mode, check):
    active = MODE_CHECKS[check]
    assert not active()
    with fake_mode:
        assert active()
    assert not active()


def test_fused_residual_declines_fakes(fake_mode):
    with fake_mode:
        blocks, partial, query = (
            torch.ones(*shape, device = "cuda") for shape in ((2, 3, 8), (2, 8), (8,))
        )
    assert not residual.fused_residual_supported(blocks, partial, query)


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
