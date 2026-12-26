# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Turing's fp16 activation rows must match the installed torchao on the projection widths."""

import pytest

torch = pytest.importorskip("torch")


def test_cpu_stays_on_torchao():
    from core.inference.diffusion_int8_fused import h3_fp16_quantizer

    stock = object()
    x = torch.empty(32, 5376, dtype = torch.float16)
    assert h3_fp16_quantizer(x, None, stock) is stock


def test_probe_rejects_one_wrong_code(monkeypatch):
    pytest.importorskip("torchao.quantization.quantize_.workflows.int8.int8_tensor")
    from torchao.quantization.granularity import PerRow
    from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor
    from core.inference import diffusion_int8_fused as f

    bad_width = None

    def launch(x, dtype, with_zero):
        q = Int8Tensor.from_hp(x, PerRow())
        if x.shape[1] == bad_width:
            q.qdata[0, 0] = 1
        return q

    monkeypatch.setattr(f, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(f, "_triton_jit_toolchain_ok", lambda: True)
    monkeypatch.setattr(f, "_kernels", lambda: object())
    monkeypatch.setattr(f, "_h3_fp16_launch", launch)
    assert f._h3_fp16_probe("cpu") is not None
    bad_width = 14336
    assert f._h3_fp16_probe("cpu") is None


def test_probe_unavailable_or_oom(monkeypatch):
    from core.inference import diffusion_int8_fused as f

    def fail(device):
        raise error

    monkeypatch.setattr(f, "_h3_fp16_probe", fail)
    error = torch.OutOfMemoryError("out of memory")
    try:
        with pytest.raises(torch.OutOfMemoryError):
            f._h3_fp16_plan(73)
        error = ImportError("compiler unavailable")
        assert f._h3_fp16_plan(73) is None
    finally:
        f._h3_fp16_plan.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a Turing CUDA device")
def test_h3_fp16_turing_actq(monkeypatch):
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip(reason = "the Triton row kernel engages only on sm75; other cards keep torchao")
    pytest.importorskip("triton")
    pytest.importorskip("torchao.kernel.intmm")
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
    from torchao.quantization.quantize_.common import (
        _choose_quant_func_and_quantize_tensor as stock,
    )
    from core.inference import diffusion_int8_fused as f

    model = torch.nn.Sequential(torch.nn.Linear(256, 256))
    quantize_(model, Int8DynamicActivationInt8WeightConfig(version = 2))
    w = model[0].weight
    monkeypatch.delenv(f.INT8_FUSED_ENV, raising = False)
    with torch.inference_mode():
        for width in (5376, 7168, 14336):
            x = torch.randn(1056, width, dtype = torch.float16, device = "cuda")
            x[0] = 0
            x[1, -1] = -65504
            x[2] *= 0.0001
            x[2, 0] = 0
            x[3, 0] = float("inf")
            x[4, 1] = float("nan")
            fast = f.h3_fp16_quantizer(x, w, stock)
            assert fast is not stock
            ref = stock(x, w.act_quant_kwargs)
            got = fast(x, w.act_quant_kwargs)
            assert torch.equal(got.qdata, ref.qdata)
            torch.testing.assert_close(got.scale, ref.scale, rtol = 0, atol = 0, equal_nan = True)
            assert f.h3_fp16_quantizer(x[:32], w, stock) is stock
        monkeypatch.setenv(f.INT8_FUSED_ENV, "0")
        assert f.h3_fp16_quantizer(x, w, stock) is stock
