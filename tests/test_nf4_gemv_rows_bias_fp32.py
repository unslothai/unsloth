# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The NF4 rows GEMV adds a bias to its fp32 sums before the single cast, as F.linear does: an fp16 sum that
only fits once the bias is added stays finite. Runs the real kernels in Triton's CPU interpreter, in a fresh
interpreter that loads nf4_gemv.py from this checkout (no GPU, no unsloth import)."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = """
import json, os, sys, types
os.environ["TRITON_INTERPRET"] = "1"
import torch
from packaging.version import Version

root = os.path.join(REPO, "unsloth")
for name, path in [("pkg", root), ("pkg.kernels", os.path.join(root, "kernels")), ("unsloth_zoo", None), ("unsloth_zoo.utils", None)]:
    mod = types.ModuleType(name)
    mod.__path__ = [] if path is None else [path]
    sys.modules[name] = mod
sys.modules["unsloth_zoo.utils"].Version = Version
from pkg.kernels import nf4_gemv as V
assert os.path.realpath(V.__file__) == os.path.realpath(os.path.join(root, "kernels", "nf4_gemv.py")), V.__file__
V._capability = lambda index: (8, 0)
V.launch = lambda kernel, grid, args, n, constexprs, *rest, **options: kernel[grid](*args, **constexprs)

N, K, BLOCK = 64, 256, 64
# Every packed nibble is 15 -> codebook value 1.0 with absmax 1.0, so W is all ones.
weight = torch.full((N * K // 2, 1), 255, dtype = torch.uint8)
absmax = torch.ones(N * K // BLOCK)
code = torch.zeros(16)
code[15] = 1.0
# Triton 3.9's interpreter rejects a scalar-masked load the rows kernel has always done ("mask has unsupported
# dtype"), with or without a bias: nothing here can run there.
try:
    V._launch(V._KERNELS, torch.ones(2, 1, K, dtype = torch.float16), weight, absmax, None, None, None, code,
              torch.empty((2, 1, N), dtype = torch.float16), N, K, BLOCK, 0, max_rows = 8)
except Exception as error:
    if "mask has unsupported dtype" in repr(error):
        print("SKIP " + repr(error)[:200])
        raise SystemExit(0)
    raise
res = []
for kernel in ("bytes", "words"):
    V._FORCE_KERNEL = kernel
    for M in (2, 3, 4, 8):
        X = torch.full((M, 1, K), 384.0, dtype = torch.float16)
        bias = torch.full((N,), -40000.0, dtype = torch.float16)
        def run(b):
            out = torch.empty((M, 1, N), dtype = torch.float16)
            return V._launch(V._KERNELS, X, weight, absmax, None, None, None, code, out, N, K, BLOCK, 0, max_rows = 8, bias = b)
        ref = (X.reshape(M, K).double() @ torch.ones(K, N, dtype = torch.float64) + bias.double()).half()
        fused = run(bias).reshape(M, N)
        plain = run(None).reshape(M, N)
        res.append([kernel, M, bool(torch.isfinite(ref).all()), bool(torch.equal(fused, ref)), float(fused[0, 0]), bool(torch.isinf(plain).all())])
print("OUT " + json.dumps(res))
"""


def test_rows_gemv_adds_the_bias_before_rounding():
    code = f"REPO = {REPO!r}\n" + textwrap.dedent(BODY)
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "")
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 600, cwd = REPO
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    skipped = [l for l in proc.stdout.splitlines() if l.startswith("SKIP ")]
    if skipped:
        # Triton 3.9 interpreter rejects the kernel's scalar-masked loads (with or without a bias).
        pytest.skip(
            reason = "this Triton's CPU interpreter cannot run the rows kernel: " + skipped[0][5:]
        )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    for kernel, M, ref_finite, equal, sample, plain_inf in json.loads(lines[-1][4:]):
        assert ref_finite, (kernel, M)
        # 384 * 256 = 98304 overflows fp16 alone; minus 40000 it is 58304, which fits.
        assert equal, (kernel, M, sample)
        assert plain_inf, (kernel, M)
