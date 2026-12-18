# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused NVFP4 dequantizer returns torchao's `NVFP4Tensor.dequantize` bit for bit: every packed code byte
against every E4M3 scale byte (negative, subnormal and NaN scales included), with and without a per-tensor scale,
into bfloat16, float16 and float32, plain and swizzled scales. The CPU check runs the kernel in the Triton
interpreter in a subprocess; the CUDA check goes through the public entry point. The per-tensor amax helper
matches torch.max(torch.abs(t)), NaN and infinities included."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from real_accelerator import has_real_unsloth_accelerator, unsloth_device_type

DEVICE = unsloth_device_type()
import torch

pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "unsloth" / "kernels" / "nvfp4_fused_quant.py"

CASES = textwrap.dedent(
    """
    import torch
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    def payloads():
        # 256 rows (one per scale byte) x 256 packed bytes (every code pair): K = 512, 32 blocks per row.
        q = torch.arange(256, dtype = torch.int32).to(torch.uint8).repeat(256, 1)
        s = torch.arange(256, dtype = torch.int32).to(torch.uint8)[:, None].repeat(1, 32)
        s = s.roll(shifts = 7, dims = 1).contiguous()
        gen = torch.Generator().manual_seed(0)
        q2 = torch.randint(0, 256, (130, 40), generator = gen, dtype = torch.int32).to(torch.uint8)
        s2 = torch.randint(8, 120, (130, 5), generator = gen, dtype = torch.int32).to(torch.uint8)
        return [(q, s), (q2, s2)]

    def reference(q, s, pts, dtype):
        t = NVFP4Tensor(q, s.view(torch.float8_e4m3fn), 16, dtype, pts)
        return t.dequantize(dtype)

    def same(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[a.dtype]
        na, nb = torch.isnan(a), torch.isnan(b)
        return torch.equal(na, nb) and torch.equal(a.view(bits)[~na], b.view(bits)[~nb])
    """
)

INTERPRETER_SCRIPT = CASES + textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("fq", sys.argv[1])
    fq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fq)
    bad = []
    for i, (q, s) in enumerate(payloads()):
        for pts in (None, torch.tensor(0.0371, dtype = torch.float32), torch.tensor(3.0e-7)):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                # The interpreter truncates float32 -> bfloat16 (compiled Triton rounds to nearest even, checked on
                # CUDA below): take the float32 output and round it as the compiled cast does.
                launch = torch.float32 if dtype == torch.bfloat16 else dtype
                got = fq._dequantize_launch(q, s, None if pts is None else pts.reshape(1), launch).to(dtype)
                if not same(got, reference(q, s, pts, dtype)):
                    bad.append((i, None if pts is None else float(pts), str(dtype)))
    print("BAD", bad)
    sys.exit(1 if bad else 0)
    """
)


def test_fused_dequant_matches_torchao_in_interpreter():
    pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    env = dict(os.environ, TRITON_INTERPRET = "1", OMP_NUM_THREADS = "4")
    r = subprocess.run(
        [sys.executable, "-c", INTERPRETER_SCRIPT, str(KERNEL)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]


def test_dequant_fallbacks(monkeypatch):
    from unsloth.kernels import nvfp4_fused_quant as fq

    q = torch.zeros(4, 16, dtype = torch.uint8)
    s = torch.ones(4, 2, dtype = torch.uint8).view(torch.float8_e4m3fn)
    assert fq.nvfp4_dequantize_fused(q, s, None, torch.bfloat16) is None  # CPU: torchao's path
    t = torch.tensor([1.0, -3.0, float("nan"), float("-inf")])
    for x in (t, t[:2], t[3:], torch.tensor([-0.0, 0.0])):
        a, b = fq.nvfp4_amax(x), torch.max(torch.abs(x))
        assert a.dtype == b.dtype and (torch.equal(a, b) or (a.isnan() and b.isnan()))


@pytest.mark.skipif(not has_real_unsloth_accelerator(), reason = "needs a supported accelerator")
def test_fused_dequant_matches_torchao_on_cuda(monkeypatch):
    pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from torchao.prototype.mx_formats.utils import to_blocked
    from unsloth.kernels import nvfp4_fused_quant as fq

    scope = {}
    exec(CASES, scope)
    for q, s in scope["payloads"]():
        q, s = q.to(DEVICE), s.to(DEVICE)
        for pts in (None, torch.tensor(0.0371, device = DEVICE)):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                ref = scope["reference"](q, s, pts, dtype)
                got = fq.nvfp4_dequantize_fused(q, s.view(torch.float8_e4m3fn), pts, dtype)
                assert got is not None and scope["same"](got, ref)
                M, K = q.shape[0], q.shape[1] * 2
                if M % 128 == 0 and (K // 16) % 4 == 0:
                    sw = to_blocked(s.view(torch.float8_e4m3fn))
                    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

                    ref = NVFP4Tensor(q, sw, 16, dtype, pts, None, True).dequantize(dtype)
                    got = fq.nvfp4_dequantize_fused(q, sw, pts, dtype, True)
                    assert got is not None and scope["same"](got, ref)
    x = torch.randn(4096, 2048, device = DEVICE, dtype = torch.bfloat16)
    x[5, 7] = float("nan")
    for t in (x, x[:5], x[6:] * 1e30):
        a, b = fq.nvfp4_amax(t), torch.max(torch.abs(t))
        assert a.dtype == b.dtype and (torch.equal(a, b) or (a.isnan() and b.isnan()))
    monkeypatch.setenv(fq.NVFP4_FUSED_QUANT_ENV, "0")
    assert fq.nvfp4_dequantize_fused(q, s.view(torch.float8_e4m3fn), None, torch.bfloat16) is None
