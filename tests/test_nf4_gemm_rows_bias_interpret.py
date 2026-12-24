# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CPU, Triton interpreter: the stand-in's 2 to 16 row NF4 tl.dot kernel adds the bias to its fp32 sum before
the one rounding to 16 bits, as F.linear and bitsandbytes' fused fp16 gemm_4bit do. Rounding first turned a
finite fp16 result into inf where the bias cancels a sum above 65504. Both the direct store and the split K
reduce are covered. TRITON_INTERPRET must be set before triton imports, so the check runs in a subprocess."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import importlib.util, json, sys, types, torch
    root = sys.argv[1]
    # Load unsloth/kernels/nf4_gemm_rows.py and its relative imports without the package __init__ (needs a GPU).
    for name, path in (("pkg", root + "/unsloth"), ("pkg.kernels", root + "/unsloth/kernels")):
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module
    # nf4.py only needs unsloth_zoo.utils.Version; unsloth_zoo's own import probes for a GPU.
    from packaging.version import Version
    zoo, zoo_utils = types.ModuleType("unsloth_zoo"), types.ModuleType("unsloth_zoo.utils")
    zoo.__path__, zoo_utils.Version, zoo.utils = [], Version, zoo_utils
    sys.modules.update({"unsloth_zoo": zoo, "unsloth_zoo.utils": zoo_utils})
    spec = importlib.util.spec_from_file_location(
        "pkg.kernels.nf4_gemm_rows", root + "/unsloth/kernels/nf4_gemm_rows.py"
    )
    R = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = R
    spec.loader.exec_module(R)
    assert R.__file__.startswith(root), R.__file__

    N, K, blocksize = 64, 256, 64
    # Every packed byte 0xFF: both nibbles are code 15, which this codebook maps to +1, absmax 1 -> W = +1.
    W = torch.full((N * K // 2, 1), 255, dtype = torch.uint8)
    absmax = torch.ones(N * K // blocksize, dtype = torch.float32)
    code = torch.zeros(16, dtype = torch.float32)
    code[15] = 1.0
    X = torch.full((8, K), 384.0, dtype = torch.float16)  # each output sums to 98304, above fp16's 65504
    bias = torch.full((N,), -40000.0, dtype = torch.float16)  # 98304 - 40000 = 58304, finite in fp16
    expected = (X.double() @ torch.ones(K, N, dtype = torch.float64) + bias.double()).half()
    assert torch.isfinite(expected).all()
    expected_no_bias = (X.double() @ torch.ones(K, N, dtype = torch.float64)).half()
    res = {}
    for split in (1, 2):
        config = (64, 128, split, 4, 2)
        assert K % (config[1] * config[2]) == 0
        args = (R._nf4_gemm_rows_kernel, R._splitk_sum_kernel, X, W, absmax, None, None, None, code,
                blocksize, 0, N, K, config)
        out = R._run(*args, bias = bias)
        plain = R._run(*args)
        res[str(split)] = {
            "finite": bool(torch.isfinite(out).all()),
            "equal": bool(torch.equal(out, expected)),
            "sample": float(out[0, 0]),
            "plain_equal": bool(torch.equal(plain, expected_no_bias)),
        }
    print("OUT " + json.dumps(res))
    """
)


def test_gemm_rows_bias_added_before_rounding():
    env = dict(os.environ, TRITON_INTERPRET = "1")
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(ROOT)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
        cwd = ROOT,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    res = json.loads(lines[-1][4:])
    for split, r in res.items():
        assert r["finite"] and r["equal"], (split, r)
        # Without a bias the sum still overflows to inf, as F.linear's would.
        assert r["plain_equal"], (split, r)
