# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Radeon gfx11: a dual instruction read an old register, so a kernel of LoRA on experts read and wrote wild addresses."""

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


# The product that crashed: 131,072 rows, rank 16, 8 experts, tile 32 x 64 x 16, two stages.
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
