# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_fused as f
from core.inference import diffusion_minimax_h3_image as h


def test_projection_dispatch_and_asymmetric_fallback():
    w = SimpleNamespace(qdata = torch.ones(2, 4, dtype = torch.int8), scale = torch.full((2, 1), 0.125))
    layer = SimpleNamespace(weight = w, bias = None)
    q = SimpleNamespace(
        qdata = torch.full((3, 4), 5, dtype = torch.int8),
        scale = torch.full((3, 1), 4096.0),
        zero_point = torch.ones(3, 1, dtype = torch.int8),
    )

    def stock(a, b, xs):
        return (a.int() @ b.int()) * xs

    args = (layer, (1, 3, 4), torch.float16, q, stock)
    assert h._int8_project_fp32(*args).eq(8192).all()
    q.zero_point.zero_()
    calls = []

    def store(module, codes, scales, mm):
        calls.append(module)
        return (mm(codes, w.qdata.t(), scales) * w.scale.t()).half()

    q._h3_fp16_project = store
    out = h._int8_project_fp32(*args)
    assert len(calls) == 1 and tuple(out.shape) == (1, 3, 2)
    assert out.eq(10240).all()
    q._h3_fp16_project = lambda *args: None
    assert torch.equal(h._int8_project_fp32(*args), out)


def test_a_symmetric_activation_never_sums_the_weight():
    """The sum widens the weight to int64 (1.2 GB for the feed-forward) to multiply it by zero."""
    seen = []

    class Codes(torch.Tensor):
        @classmethod
        def __torch_function__(
            cls,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            seen.append(getattr(func, "__name__", ""))
            return super().__torch_function__(func, types, args, kwargs or {})

    def project(mapping):
        w = SimpleNamespace(
            qdata = torch.tensor([[1, -2, 3], [-4, 5, 127]], dtype = torch.int8).as_subclass(Codes),
            scale = torch.tensor([[0.125], [0.5]]),
            act_quant_kwargs = SimpleNamespace(mapping_type = SimpleNamespace(name = mapping)),
        )
        q = SimpleNamespace(
            qdata = torch.tensor([[7, -8, 9], [0, 1, -1]], dtype = torch.int8),
            scale = torch.tensor([[0.5], [3.0]]),
            zero_point = torch.zeros(2, 1, dtype = torch.int8),
        )
        seen.clear()
        out = h._int8_project_fp32(
            SimpleNamespace(weight = w, bias = None),
            (2, 3),
            torch.float16,
            q,
            lambda a, b, xs: (a.int() @ b.as_subclass(torch.Tensor).int()) * xs,
        )
        return out.as_subclass(torch.Tensor), "sum" in seen

    want, summed = project("ASYMMETRIC")
    assert summed
    got, summed = project("SYMMETRIC")
    assert torch.equal(got, want) and not summed


def test_probe_does_not_cache_oom(monkeypatch):
    error = torch.OutOfMemoryError("test")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch, "arange", fail)
    f._h3_fp16_store_ok.cache_clear()
    try:
        with pytest.raises(torch.OutOfMemoryError):
            f._h3_fp16_store_ok(0)
        error = RuntimeError("unsupported compiler")
        assert not f._h3_fp16_store_ok(0)
    finally:
        f._h3_fp16_store_ok.cache_clear()


def test_reject_layout_before_launch():
    acc = torch.zeros(512, 4, dtype = torch.int32).t()
    xs = torch.ones(4)
    ws = torch.ones(512)
    with pytest.raises(ValueError, match = "accumulator"):
        f._h3_fp16_store(acc, xs, ws, 1.0, 1.0)
    with pytest.raises(ValueError, match = "accumulator"):
        f._h3_fp16_store(acc.contiguous(), xs, ws[:256], 1.0, 1.0)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason = "CPU Triton interpreter")
@pytest.mark.parametrize(
    "left,right", [(1.0, 1.0), (1 / 256, 1.0), (1 / 4096, 1 / 4096), (1 / 16, 1 / 16)]
)
def test_store_rounds_only_once(left, right):
    pytest.importorskip("triton")
    acc = torch.arange(-1024, 1024, dtype = torch.int32).view(4, 512) * 32769
    xs = torch.tensor([0.25, 1.0, 0.0, 0.125])
    ws = torch.linspace(1e-5, 1e-3, 512)
    ref = acc * xs[:, None]
    assert not torch.isfinite(ref.half()).all()
    ref *= ws
    ref[:, :256] *= left
    ref[:, 256:] *= right
    out = torch.empty_like(acc, dtype = torch.float16)
    f._kernels().h3_fp16_store[(2, 4)](
        acc, xs, ws, out, 512, left, right, BLOCK = 256, num_warps = 4, enable_fp_fusion = False
    )
    assert torch.isfinite(out).all() and torch.equal(
        out.view(torch.int16), ref.half().view(torch.int16)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires sm75 CUDA")
def test_turing_matches_installed_scaled_matmul(monkeypatch):
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip(reason = "the fast store is gated to sm75 (T4 / RTX 20) only")
    pytest.importorskip("triton")
    pytest.importorskip("torchao.kernel.intmm")
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    monkeypatch.delenv(f.INT8_FUSED_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_SPEED", raising = False)
    model = torch.nn.Module()
    layer = torch.nn.Linear(5376, 7168, bias = False, dtype = torch.float16, device = "cuda")
    model.transformer_blocks = torch.nn.ModuleList([layer])
    quantize_(model, Int8DynamicActivationInt8WeightConfig(version = 2))
    assert h.int8_blocks_rescale_in_float32(model) == 1
    with torch.inference_mode():
        x = torch.randn((1024, 5376), device = "cuda", dtype = torch.float16) * 512
        assert f._h3_fp16_store_ok(x.device.index)
        calls = []
        real = f._h3_fp16_store

        def counted(*args):
            calls.append(tuple(args[0].shape))
            return real(*args)

        monkeypatch.setattr(f, "_h3_fp16_store", counted)
        monkeypatch.setenv("UNSLOTH_H3_IMAGE_FP16_STORE", "0")
        expected = model.transformer_blocks[0](x)
        assert not calls
        monkeypatch.delenv("UNSLOTH_H3_IMAGE_FP16_STORE")
        got = model.transformer_blocks[0](x)
        assert calls == [(1024, 7168)]
        assert torch.isfinite(got).all()
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
