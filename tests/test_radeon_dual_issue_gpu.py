# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Radeon gfx11: a dual instruction read an old register, so a kernel of LoRA on experts read and wrote wild addresses."""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


def _gfx11():
    try:
        return torch.cuda.get_device_properties(0).gcnArchName.startswith(("gfx110", "gfx115"))
    except Exception:
        return False


_SCRIPT = """
import unsloth, torch
from unsloth_zoo.temporary_patches.moe_grouped_fp16 import grouped_gemm
E, M, K, N = 8, 131072, 16, 64
g = torch.Generator().manual_seed(0)
a = torch.randn(M, K, device = "cuda", dtype = torch.bfloat16)
b = torch.randn(E, N, K, device = "cuda", dtype = torch.bfloat16)
for r in range(40):
    p = torch.softmax(torch.randn(E, generator = g), 0)
    n = torch.bincount(torch.multinomial(p, M, replacement = True, generator = g), minlength = E)
    ends = n.cumsum(0).to("cuda", torch.int32)
    for _ in range(25):
        out = grouped_gemm(a, b, ends, torch.bfloat16, b_trans = True, num_experts = E, ends = True,
                           backend = "triton", config = (32, 64, 16, 4, 2, 0))
    want = torch.cat([x.float() @ b[e].float().T for e, x in enumerate(a.split(n.tolist()))])
    assert (out.float() - want).abs().max() < 0.05 * want.abs().max(), r
print("ALL GOOD")
"""


@pytest.mark.skipif(not _gfx11(), reason = "needs a Radeon gfx110x or gfx115x")
def test_the_grouped_product_of_a_small_lora_survives():
    # A subprocess: a GPU memory fault can end the whole process.
    run = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output = True, text = True, timeout = 900
    )
    assert run.returncode == 0 and "ALL GOOD" in run.stdout, run.stdout[-2000:] + run.stderr[-3000:]


_COMPILED = """
import glob, os, unsloth, torch
import torch._inductor.config as config
from unsloth._triton_dual_issue import split_unsafe_pairs
config.compile_threads = 4  # worker processes
def f(x, y, i):
    j = torch.where(i > 7, i * 37 + 100000, i << 3)
    a = x * y + 1.2345
    b = torch.where(a > y, a * 0.7071 + x, y - a)
    c = torch.minimum(b * b + x, a * -3.25 + y) + (j & 12345678)
    return (c * x + b) * 1.7 + a, (j + i) ^ (j << 2), (c * a + y).sum(0) * 0.3 + b.amax(0)
g = torch.Generator("cuda").manual_seed(0)
x, y = (torch.randn(512, 777, device = "cuda", generator = g) for _ in range(2))
i = torch.randint(0, 99, (512, 777), device = "cuda", dtype = torch.int32, generator = g)
fast = torch.compile(f)
for _ in range(50):
    for got, want in zip(fast(x, y, i), f(x, y, i)):
        torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-2)
files = glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive = True)
found = [split_unsafe_pairs(open(name, encoding = "utf-8").read())[1:] for name in files]
print("KERNELS", len(files), "UNSAFE", sum(map(sum, found)))
"""


@pytest.mark.skipif(not _gfx11(), reason = "needs a Radeon gfx110x or gfx115x")
@pytest.mark.parametrize("switch", ["0", "1"])
def test_torch_compile_workers_build_repaired_kernels(tmp_path, switch):
    env = {
        **os.environ,
        "TRITON_CACHE_DIR": str(tmp_path),
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path),
        "UNSLOTH_TRITON_DUAL_ISSUE_FIX": switch,
    }
    run = subprocess.run(
        [sys.executable, "-c", _COMPILED], capture_output = True, text = True, timeout = 900, env = env
    )
    said = [line.split() for line in run.stdout.splitlines() if line.startswith("KERNELS")]
    if switch == "0" and not said:
        pytest.skip("without the repair this kernel may fail")
    assert run.returncode == 0 and said, run.stdout[-2000:] + run.stderr[-3000:]
    kernels, unsafe = int(said[0][1]), int(said[0][3])
    assert kernels > 0 and (unsafe > 0) is (switch == "0"), said
