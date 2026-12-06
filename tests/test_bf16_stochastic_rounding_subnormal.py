# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gradients near 1e-20 leave exp_avg_sq subnormal; the one-pass kernels must keep such weights finite
(gfx1151's sqrt returned NaN there, so full finetuning went NaN after one step)."""

import importlib.util
import os
import subprocess
import sys

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "optimizers",
    "bf16_stochastic_rounding.py",
)
_GRADS = [0.0, 1e-45, 1e-40, 1e-30, 1e-22, 1e-20, 1e-19, 1e-18, 1e-15, 1e-5, 1.0]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.triton is None:
        pytest.skip("triton.language did not import, so the module has no one-pass kernels")
    return module


_INTERPRETED = r"""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("_sr_interp", sys.argv[1])
sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
tl = sr.tl

@sr.triton.jit
def k(X, Y, Z, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    ok = i < N
    x = tl.load(X + i, ok, 1.0)
    tl.store(Y + i, sr._sqrt_rn(x), ok)
    tl.store(Z + i, sr._sqrt(x), ok)

g = torch.Generator().manual_seed(0)
bits = torch.cat([torch.randint(1, 1 << 23, (2000,), generator = g), torch.randint(1 << 23, 0x7F800000, (2000,), generator = g)])
x = bits.to(torch.int32).view(torch.float32)
x = torch.cat([x, torch.tensor([0.0, 1.1754943508222875e-38, 1.1754942e-38, 1.401298464324817e-45])])
y, z = torch.empty_like(x), torch.empty_like(x)
k[(1,)](x, y, z, x.numel(), BLOCK = 8192)
ref = torch.sqrt(x.double()).float()
assert torch.equal(y.view(torch.int32), ref.view(torch.int32)), "sqrt_rn"
assert torch.equal(z.view(torch.int32), ref.view(torch.int32)), "sqrt"
print("OK")
"""


def test_subnormal_sqrt_is_exact_interpreted():
    # The rescale is exact: both helpers match a correctly rounded sqrt bit for bit, subnormals included.
    env = dict(os.environ, TRITON_INTERPRET = "1")
    out = subprocess.run(
        [sys.executable, "-c", _INTERPRETED, _PATH],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout + out.stderr


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU to run the one-pass kernels")
@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_tiny_gradients_keep_weights_finite(grad_dtype):
    sr = _load("_bf16_sr_subnormal")
    assert sr._triton_ok(torch.device("cuda"))
    grads = torch.tensor(_GRADS + [-x for x in _GRADS])
    n = grads.numel()
    p = torch.full((n,), 0.0123, dtype = torch.bfloat16, device = "cuda")
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    g = grads.to(grad_dtype).cuda()
    # lr = 0 (a warmup step): the weight must come back unchanged.
    sr._adamw_kernel[sr._grid(n)](
        p, g, m, v, n, 1 << 40, 0, 1.0, 0.1, 0.999, 0.001, -0.0, 0.001**0.5, 1e-8,
        BLOCK = sr._BLOCK, enable_fp_fusion = False,
    )  # fmt: skip
    torch.cuda.synchronize()
    assert torch.isfinite(m.float()).all() and torch.isfinite(v.float()).all()
    assert torch.equal(p, torch.full_like(p, 0.0123)), p.float().tolist()


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU to run the one-pass kernels")
def test_tiny_gradient_full_step_matches_float32_route():
    sr = _load("_bf16_sr_subnormal_step")
    torch.manual_seed(0)
    w = (torch.randn(4096) * 0.02).to(torch.bfloat16)
    grads = torch.randn(4096) * 1e-19
    weights = []
    for fused in ("1", "0"):
        os.environ["UNSLOTH_BF16_SR_FUSED"] = fused
        try:
            p = torch.nn.Parameter(w.clone().cuda())
            opt = torch.optim.AdamW([p], lr = 1e-5, weight_decay = 0.0)
            sr.enable_bf16_stochastic_rounding(opt, verbose = False)
            for _ in range(2):
                p.grad = grads.to(torch.bfloat16).cuda()
                opt.step()
            weights.append(p.detach().float().cpu())
        finally:
            os.environ.pop("UNSLOTH_BF16_SR_FUSED", None)
    fused_w, copy_w = weights
    assert torch.isfinite(fused_w).all() and torch.isfinite(copy_w).all()
    # The two routes draw different noise; both stay within one bfloat16 step of each other.
    assert (fused_w - copy_w).abs().max() <= w.float().abs().max() * 2**-7
