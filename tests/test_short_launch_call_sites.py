# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""RoPE, SwiGLU and large head attention hand launch_eager what Triton's own launch would bind. launch() falls back
to the slow path without a word when the constexprs are not the tail of the signature, so check that here, no GPU needed."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from unsloth.kernels import large_head_attention as LH  # noqa: E402
from unsloth.kernels import rope_embedding as ROPE  # noqa: E402
from unsloth.kernels import swiglu as GLU  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def record(kernel, grid, args, n_tensors, constexprs, device, **options):
        names = list(kernel.arg_names)
        assert set(names[len(args) :]) == set(constexprs), names[len(args) :]
        assert all(isinstance(a, torch.Tensor) for a in args[:n_tensors])
        assert all(type(g) is int for g in grid)
        assert set(options) <= {"num_warps", "num_stages", "enable_fp_fusion"}
        seen.append((kernel, dict(zip(names, args))))

    for module in (LH, ROPE, GLU):
        monkeypatch.setattr(module, "launch_eager", record)
        if hasattr(module, "torch_gpu_device"):
            monkeypatch.setattr(module, "torch_gpu_device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    return seen


def test_rope(calls):
    q, k = torch.randn(2, 8, 5, 64), torch.randn(2, 4, 5, 64)
    cos, sin = torch.randn(5, 64), torch.randn(5, 64)
    for key in (k, None):
        ROPE._rope_launch(q, q, key, key, cos, sin, None, False, False, True, ROPE._eager_kernel)
    (kernel, bound), (_, alone) = calls
    assert bound["Q"] is q and bound["K"] is k and bound["cos"] is cos and bound["sin"] is sin
    assert bound["n_heads_K"] == 4 and alone["n_heads_K"] == 0


def test_rope_with_a_wrapper_keeps_triton(calls):
    q, cos, seen = torch.randn(1, 2, 3, 8), torch.randn(3, 8), []

    class Wrapped:
        def __getitem__(self, grid):
            return lambda *a, **k: seen.append((grid, len(a), k))

    ROPE._rope_launch(
        q, q, None, None, cos, cos, None, False, False, True, lambda kernel: Wrapped()
    )
    assert not calls and len(seen) == 1 and seen[0][2]["enable_fp_fusion"] is True


def test_swiglu(calls):
    x = torch.empty(4, 32, device = "meta")
    GLU.swiglu_fg_kernel(x, x)
    GLU.swiglu_DWf_DW_dfg_kernel(x, x, x)
    assert [c[0] for c in calls] == [GLU._fg_kernel, GLU._DWf_DW_dfg_kernel]


def test_large_head_attention(calls, monkeypatch):
    tile = (32, 32, 4, 1)
    monkeypatch.setattr(LH, "_tiles", lambda device, D: dict(fwd = tile, dkdv = tile, dq = tile))
    monkeypatch.setattr(LH, "_dkdv_splits", lambda *a: 1)
    q, k = torch.randn(1, 2, 6, 512), torch.randn(1, 1, 6, 512)
    lo, hi = torch.zeros(1, 6, dtype = torch.int32), torch.arange(6, dtype = torch.int32)[None]
    o, lse = LH._fwd_impl(q, k, k, lo, hi, 0.1)
    LH._bwd_impl(o, q, k, k, o, lse, lo, hi, 0.1)
    want = [LH._lh_fwd.fn, LH._lh_bwd_pre, LH._lh_bwd_dkdv.fn, LH._lh_bwd_dq.fn]
    assert [c[0] for c in calls] == want
