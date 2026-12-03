# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fp8-int4 fake quant of fp16 weights: an all-zero group of 128 is 0, not NaN.

The int4 group scale is clamped at 1e-6, whose fp16 reciprocal is inf, so an all-zero group gave 0 * inf = NaN
(and a group with amax under about 1.2e-4 gave inf codes) where the export divides in fp32 and writes zeros.
The floor is now the smallest fp16 value with a finite reciprocal; bf16 / fp32 and every other fp16 group are
unchanged. The fused kernel (kernels/qat_int4.py) takes the same floor, checked here in the Triton interpreter."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
fq = pytest.importorskip("torchao.quantization.qat.fake_quantizer")
if not hasattr(getattr(fq, "Int4WeightFakeQuantizer", None), "_fp8_activations_forward"):
    pytest.skip("torchao without the fp8-int4 weight quantizer", allow_module_level = True)

from unsloth.models import _qat_fp8_ste as ste  # noqa: E402


def _quantizer():
    from torchao.quantization.qat.fake_quantize_config import Int4WeightFakeQuantizeConfig
    assert ste._install_int4_weight_ste()
    return fq.Int4WeightFakeQuantizer(
        Int4WeightFakeQuantizeConfig(group_size = 128, activation_dtype = torch.float8_e4m3fn)
    )


def _weights(dtype):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 512, generator = g)
    w[0, :128] = 0.0  # all-zero group, rest of the row normal
    w[1] = 0.0  # all-zero row
    w[2, 128:256] = -0.0
    w[3, :128] *= 1e-5  # group amax ~4e-5: scale under the fp16 floor
    w[4, 256:384] = 0.0
    w[4, 300] = 3e-5  # one tiny value in an otherwise zero group
    return w.to(dtype)


def _old_forward(quantizer, w):
    """The fp8-int4 weight stage with torchao's 1e-6 floor, as before this change."""
    from torchao.quantization import PerRow

    w_fp8 = ste._Float8FakeQuantizeSTE.apply(w, torch.float8_e4m3fn, PerRow(), 1e-12, None)
    grouped = w_fp8.view(w_fp8.shape[0], -1, 128)
    scale = torch.clamp(torch.amax(torch.abs(grouped), dim = -1) / 8, min = 1e-6)
    out = fq._fake_quantize_affine(
        w_fp8,
        (1, 128),
        scale,
        torch.zeros_like(scale),
        quant_dtype = torch.int8,
        quant_min = -8,
        quant_max = 7,
    )
    return out.to(w.dtype)


def test_fp16_zero_and_tiny_groups_are_finite():
    quantizer = _quantizer()
    w = _weights(torch.float16)
    with torch.no_grad():
        out = quantizer(w)
        old = _old_forward(quantizer, w)
    assert torch.isfinite(out).all()
    assert old.isnan().any()  # the defect this guards against
    for row, cols in ((0, slice(0, 128)), (1, slice(None)), (2, slice(128, 256))):
        assert torch.equal(
            out[row, cols].view(torch.int16), torch.zeros_like(out[row, cols]).view(torch.int16)
        )
    # Groups whose scale is above the floor are bitwise unchanged.
    grouped = out.view(8, -1, 128)
    old_grouped = old.view(8, -1, 128)
    same = torch.ones(8, 4, dtype = torch.bool)
    same[0, 0] = same[1] = same[2, 1] = same[3, 0] = same[4, 2] = False
    assert torch.equal(grouped[same].view(torch.int16), old_grouped[same].view(torch.int16))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_other_dtypes_unchanged(dtype):
    dtype = getattr(torch, dtype)
    assert ste.int4_group_scale_floor(dtype) == float(torch.tensor(1e-6, dtype = dtype))
    quantizer = _quantizer()
    w = _weights(dtype)
    with torch.no_grad():
        out = quantizer(w)
    assert torch.equal(out, _old_forward(quantizer, w)) and torch.isfinite(out).all()


def test_fp16_floor_is_the_smallest_with_a_finite_reciprocal():
    floor = torch.tensor(ste.int4_group_scale_floor(torch.float16), dtype = torch.float16)
    assert torch.isfinite(torch.reciprocal(floor))
    below = torch.nextafter(floor, torch.tensor(0.0, dtype = torch.float16))
    assert torch.isinf(torch.reciprocal(below))


_SCRIPT = textwrap.dedent(
    """
    import contextlib, importlib, sys, types
    import torch

    root = sys.argv[1]
    for name in ("unsloth", "unsloth.kernels", "unsloth.models"):
        pkg = types.ModuleType(name)
        pkg.__path__ = [root + "/" + name.replace(".", "/")]
        sys.modules[name] = pkg
    rocm = types.ModuleType("unsloth.rocm_build")
    rocm.is_rocm_torch = lambda _torch: False
    sys.modules["unsloth.rocm_build"] = rocm
    qat_int4 = importlib.import_module("unsloth.kernels.qat_int4")
    torch.cuda.device = lambda _device: contextlib.nullcontext()
    merged = torch.randn(8, 512, generator = torch.Generator().manual_seed(0))
    merged[0, :128] = 0.0
    merged[1] = 0.0
    merged[3, :128] *= 1e-5
    merged[4, 256:384] = 0.0
    merged[4, 300] = 3e-5
    W = merged.to(torch.float16)
    out = qat_int4.fp8_int4_quantized(merged, W, 128)
    ok = bool(torch.isfinite(out).all()) and bool((out[0, :128] == 0).all()) and bool((out[1] == 0).all())
    print("FINITE", bool(torch.isfinite(out).all()), "NAN", int(out.isnan().sum()), "ZERO_GROUP", out[0, :4].tolist())
    sys.exit(0 if ok else 1)
    """
)


def test_interpreted_fused_kernel_fp16_zero_group(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "check.py"
    script.write_text(_SCRIPT)
    run = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]


def test_fp16_quantizer_compiles_fullgraph_in_a_fresh_process():
    # A first compile with no eager call before it must not trace the floor search (data-dependent loop).
    code = textwrap.dedent(
        """
        import importlib, sys, types, torch
        for name in ("unsloth", "unsloth.models"):
            pkg = types.ModuleType(name)
            pkg.__path__ = [sys.argv[1] + "/" + name.replace(".", "/")]
            sys.modules[name] = pkg
        from torchao.quantization.qat import fake_quantizer as fq
        from torchao.quantization.qat.fake_quantize_config import Int4WeightFakeQuantizeConfig
        ste = importlib.import_module("unsloth.models._qat_fp8_ste")
        assert ste._install_int4_weight_ste()
        q = fq.Int4WeightFakeQuantizer(
            Int4WeightFakeQuantizeConfig(group_size = 128, activation_dtype = torch.float8_e4m3fn)
        )
        w = torch.randn(4, 256).half()
        w[0, :128] = 0
        out = torch.compile(q, backend = "eager", fullgraph = True)(w)
        assert torch.isfinite(out).all()
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(ROOT)], capture_output = True, text = True, timeout = 600
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
