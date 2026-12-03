# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""kernels/qat_int4.py's fp8-int4 kernel run by the Triton interpreter on CPU is bitwise Unsloth's eager fp8-int4
weight fake quantizer (the straight-through rowwise fp8 stage of _qat_fp8_ste.py, then torchao's int4 groups):
zero, signed zero and subnormal rows, e4m3 and int4 ties, a zero group, outliers, NaN and inf. bf16 only: on CPU
PyTorch divides an fp16 amax by 448 exactly, on CUDA (what the kernel matches) as a multiply by float32(1 / 448)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("torch")
pytest.importorskip("triton")
fq = pytest.importorskip("torchao.quantization.qat.fake_quantizer")
if not hasattr(getattr(fq, "Int4WeightFakeQuantizer", None), "_fp8_activations_forward"):
    pytest.skip("torchao without the fp8-int4 weight quantizer", allow_module_level = True)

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
    ste = importlib.import_module("unsloth.models._qat_fp8_ste")
    torch.cuda.device = lambda _device: contextlib.nullcontext()
    from torchao.quantization.qat import fake_quantizer as fq
    from torchao.quantization.qat.fake_quantize_config import Int4WeightFakeQuantizeConfig

    assert ste._install_int4_weight_ste()
    bad = []
    for rows, cols, group, seed in ((12, 1024, 128, 0), (13, 384, 128, 1), (2, 512, 32, 2)):
        g = torch.Generator().manual_seed(seed)
        merged = torch.randn(rows, cols, generator = g)
        merged[::3] *= 0.02
        merged[0] = 0.0
        if rows >= 12:
            merged[1] = -0.0
            merged[2, :128] = 0.375
            merged[3] *= 1e-39
            merged[4, :128] *= 1e30
            merged[5, :128] = 0.01
            merged[5, 7] = 9.0
            merged[6, :128] = 0.0
            merged[6] *= 1e-13  # row amax under the 1e-12 floor
            merged[7, 3] = 4e4  # the rest of the row lands in e4m3 subnormals
            merged[8] = torch.tensor([448.0, 1.0625, 1.1875, -1.0625, 0.53125, -0.53125, 2**-10, -(2**-10)] * (cols // 8))
            merged[9] = torch.tensor([7.0, 0.5, -0.5, 1.5, -1.5, 2.5, 3.5, -3.5] * (cols // 8))
            merged[10, 5] = float("nan")
            merged[11, 7] = float("inf")
        W = merged.to(torch.bfloat16)
        quantizer = fq.Int4WeightFakeQuantizer(
            Int4WeightFakeQuantizeConfig(group_size = group, activation_dtype = torch.float8_e4m3fn)
        )
        with torch.no_grad():
            eager = quantizer(merged.to(torch.bfloat16))
        fused = qat_int4.fp8_int4_quantized(merged, W, group)
        keep = ~eager.isnan()
        if not torch.equal(fused.isnan(), eager.isnan()) or not torch.equal(
            fused[keep].view(torch.int16), eager[keep].view(torch.int16)
        ):
            bad.append((rows, cols, group, int((fused[keep] != eager[keep]).sum())))
    print("BAD", bad)
    sys.exit(1 if bad else 0)
    """
)


def test_interpreted_kernel_is_bitwise_the_eager_quantizer(tmp_path):
    script = tmp_path / "check.py"
    script.write_text(_SCRIPT)
    env = dict(os.environ, TRITON_INTERPRET = "1")
    run = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
