# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The grouped kernel can start from a LoRA term, so that a small LoRA is not rounded away in bf16."""

import sys
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

pytest.importorskip("triton", reason = "the grouped GEMM is a Triton kernel")

try:
    from unsloth.kernels.moe.grouped_gemm import interface as gg
    from unsloth.kernels.moe.grouped_gemm.kernels.tuning import (
        KernelConfigBackward_dX,
        KernelConfigForward,
    )
except Exception as exc:  # pragma: no cover - depends on the installed stack
    pytest.skip(reason = f"grouped_gemm is unimportable here: {exc}", allow_module_level = True)

E, TOPK, T, K, N = 6, 2, 64, 128, 64
TILES = dict(BLOCK_SIZE_M = 32, BLOCK_SIZE_N = 32, BLOCK_SIZE_K = 32, num_warps = 4, num_stages = 2)
CONFIGS = dict(
    kernel_config_fwd = KernelConfigForward(**TILES),
    kernel_config_bwd_dX = KernelConfigBackward_dX(**TILES),
)


def _routing(device):
    scores = torch.randn(T, E, generator = torch.Generator().manual_seed(0))
    scores[:, 1] = -9  # an expert without rows
    index = torch.topk(scores, TOPK).indices.view(-1).to(device)
    sizes = torch.bincount(index, minlength = E).to(torch.int32)
    return index, sizes, torch.argsort(index, stable = True).to(torch.int32)


def _case(device, dtype, permute_x):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(T if permute_x else T * TOPK, K, generator = g).to(device, dtype)
    w = (torch.randn(E, N, K, generator = g) * K**-0.5).to(device, dtype)
    addend = (torch.randn(T * TOPK, N, generator = g) * 1e-3).to(device, dtype)
    return x, w, addend


def _call(x, w, addend, sizes, gather, permute_x):
    return gg.grouped_gemm(
        X = x, W = w, m_sizes = sizes, topk = TOPK, gather_indices = gather, permute_x = permute_x,
        permute_y = not permute_x, is_first_gemm = permute_x, dX_only = True, addend = addend, **CONFIGS,
    )  # fmt: skip


def _plain(x, w, addend, index, gather, permute_x):
    gather = gather.long()
    rows = x[gather // TOPK] if permute_x else x
    y = torch.einsum("mk,mnk->mn", rows, w[index[gather]]) + addend
    return y if permute_x else y[torch.argsort(gather)]


@pytest.mark.parametrize("permute_x", [True, False])
def test_the_addend_gets_its_own_gradient(monkeypatch, permute_x):
    index, sizes, gather = _routing("cpu")
    x, w, addend = (t.double() for t in _case("cpu", torch.float32, permute_x))
    seen = []

    def forward(**kwargs):
        seen.append(kwargs["addend"])
        return _plain(kwargs["X"], kwargs["W"], kwargs["addend"], index, gather, permute_x)

    monkeypatch.setattr(gg, "grouped_gemm_forward", forward)
    monkeypatch.setattr(gg, "grouped_gemm_dX", lambda **kwargs: torch.zeros(T * TOPK, K).double())
    grads = []
    for fn in (_call, lambda *a: _plain(*a[:3], index, *a[4:])):
        a = addend.clone().requires_grad_(True)
        y = fn(x.clone().requires_grad_(True), w, a, sizes, gather, permute_x)
        (y * torch.arange(y.numel()).view_as(y)).sum().backward()
        grads.append(a.grad)
    assert len(seen) == 1 and torch.equal(*grads)


def test_without_an_addend_the_call_is_the_old_one(monkeypatch):
    seen = []
    monkeypatch.setattr(gg.GroupedGemm, "apply", lambda *args: seen.append(len(args)))
    x, w, _ = _case("cpu", torch.float32, True)
    _, sizes, gather = _routing("cpu")
    _call(x, w, None, sizes, gather, True)
    assert seen == [15]


@pytest.mark.skipif(not has_real_cuda(), reason = "grouped GEMM needs a real CUDA device")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("permute_x", [True, False])
def test_a_small_addend_arrives(permute_x, dtype, compiled):
    index, sizes, gather = _routing("cuda")
    x, w, addend = _case("cuda", dtype, permute_x)
    fn = torch.compile(_call) if compiled else _call
    small = addend.float().mul(0.2).to(dtype)
    got = [fn(x, w, s * small, sizes, gather, permute_x).double() for s in (1, -1)]
    change = 2 * small.double() if permute_x else 2 * small.double()[torch.argsort(gather)]
    share = float(((got[0] - got[1]) * change).sum() / change.square().sum())
    assert share == pytest.approx(1.0, abs = 0.05)

    out, grads = [], []
    for f, d in ((fn, dtype), (lambda *a: _plain(*a[:3], index, *a[4:]), torch.float32)):
        xs, a = (t.to(d, copy = True).requires_grad_(True) for t in (x, addend))
        y = f(xs, w.to(d), a, sizes, gather, permute_x)
        (y.float() * torch.linspace(-1, 1, y.numel(), device = "cuda").view_as(y)).sum().backward()
        out.append(y.float())
        grads.append((xs.grad.float(), a.grad.float()))
    assert (out[0] - out[1]).norm() <= 1e-2 * out[1].norm()
    for got, want in zip(*grads):
        assert (got - want).norm() <= 1e-2 * want.norm()
