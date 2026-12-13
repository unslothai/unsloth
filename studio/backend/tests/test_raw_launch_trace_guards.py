# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Raw Triton launches (ROCm heads-major copy, FLUX.3 Q/K norm+RoPE, MiniMax-H3 row ops) write memory no tracer
or Python mode can see: jit.trace, FakeTensor / dispatch modes and TorchFunctionMode must get the stock ops, with
no launch attempted (CPU, launches replaced by spies)."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from torch.overrides import TorchFunctionMode  # noqa: E402

from core.inference import diffusion_attention as A  # noqa: E402
from core.inference import diffusion_flux3_qk_rope as qr  # noqa: E402
from core.inference import video_minimax_h3_rowmod as R  # noqa: E402


class _PlusOneContiguous(TorchFunctionMode):
    """Observes every torch call; adds one to ``contiguous`` results (a mode that transforms an op)."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        self.seen.append(getattr(func, "__name__", str(func)))
        out = func(*args, **(kwargs or {}))
        if getattr(func, "__name__", "") == "contiguous":
            out = out + 1
        return out


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


# ---- heads-major copy -----------------------------------------------------------------------------------------


@pytest.fixture
def hm_spy(fake_cuda, monkeypatch):
    monkeypatch.delenv(A.ROCM_HEADS_MAJOR_COPY_ENV, raising = False)
    monkeypatch.setattr(A, "_HM_FAILED", [False])
    launches = []

    def kernel():
        class _K:
            def __getitem__(self, grid):
                def run(src, dst, *a, **k):
                    launches.append(tuple(src.shape))
                    dst.copy_(src.permute(0, 2, 1, 3))  # out-of-band in the real kernel

                return run

        return _K()

    monkeypatch.setattr(A, "_heads_major_kernel", kernel)
    return launches


def _bshd():
    full = torch.randn(2, 70, 3 * 2 * 64, generator = torch.Generator().manual_seed(3)).to(
        torch.bfloat16
    )
    return full[..., : 2 * 64].unflatten(-1, (2, 64))


def test_heads_major_spy_engages_in_eager(hm_spy):
    t = _bshd()
    got = A._heads_major(t)
    assert hm_spy == [tuple(t.shape)]
    assert torch.equal(got, t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3))


def test_heads_major_declines_under_a_function_mode(hm_spy):
    t = _bshd()
    with _PlusOneContiguous() as mode:
        got = A._heads_major(t)
    assert hm_spy == [] and "contiguous" in mode.seen
    assert torch.equal(got, t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3) + 1)


def test_heads_major_declines_under_jit_trace(hm_spy):
    t1, t2 = _bshd(), _bshd() * 2
    traced = torch.jit.trace(lambda x: A._heads_major(x) * 1, (t1,), check_trace = False)
    assert hm_spy == [] and not A._HM_FAILED[0]
    assert torch.equal(traced(t2), t2.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3))


# ---- FLUX.3 Q/K norm + RoPE ----------------------------------------------------------------------------------


def _flux_args():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 9, 24, 128, generator = g).to(torch.bfloat16)
    w = torch.rand(128, generator = g) + 0.5
    ang = torch.rand(9, 128, generator = g)
    return x, w, ang.cos(), ang.sin(), torch.bfloat16


def test_flux3_eligible_in_eager(fake_cuda):
    assert qr.eligible(*_flux_args())


def test_flux3_declines_under_a_function_mode_and_jit_trace(fake_cuda):
    args = _flux_args()
    with _PlusOneContiguous():
        assert not qr.eligible(*args)
    seen = []

    def body(x):
        seen.append(qr.eligible(x, *args[1:]))
        return x * 1

    torch.jit.trace(body, (args[0],), check_trace = False)
    assert seen == [False]


def test_flux3_fake_tensors_never_reach_the_launch(fake_cuda, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.delenv(qr.QK_NORM_ROPE_ENV, raising = False)
    monkeypatch.setattr(
        qr, "verdict", lambda *a, **k: {"exact": True, "faster": True, "real_checked": True}
    )
    launches = []
    monkeypatch.setattr(qr, "launch", lambda x, *a, **k: launches.append(type(x).__name__) or x)
    x, w, cos, sin, dt = _flux_args()
    mode = FakeTensorMode(allow_non_fake_inputs = True)
    fx, fw, fc, fs = (mode.from_tensor(t) for t in (x, w, cos, sin))
    assert not qr.eligible(fx, fw, fc, fs, dt)  # a fake tensor outside the mode
    norm = torch.nn.RMSNorm(128, eps = 1e-6)
    with mode, torch.no_grad():
        assert qr._fused_one(norm, fx, (fc, fs), dt) is None
    assert launches == []


# ---- MiniMax-H3 row ops ---------------------------------------------------------------------------------------


@pytest.fixture
def rowmod(fake_cuda, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    monkeypatch.delenv("UNSLOTH_H3_ROW_MOD", raising = False)
    monkeypatch.delenv("UNSLOTH_H3_ROW_MOD_ROCM", raising = False)
    monkeypatch.setattr(R, "verdict", lambda t: {"exact": True, "use": True})
    launches = []
    monkeypatch.setattr(
        R,
        "_launch_modulate",
        lambda x, s, sh, i: launches.append("mod") or R.reference_modulate(x, s, sh, i),
    )
    return launches


def test_rowmod_engages_in_eager(rowmod):
    x, (s0, s1, *_r), idx, _out = R._probe("cpu", torch.bfloat16, 64, 5, rows = 9)
    R.modulate(x, s1, s0, idx)
    assert rowmod == ["mod"]


def test_rowmod_declines_under_a_function_mode_and_jit_trace(rowmod):
    x, (s0, s1, *_r), idx, _out = R._probe("cpu", torch.bfloat16, 64, 5, rows = 9)
    with _PlusOneContiguous():
        assert not R._use(x, idx, s1, s0)
        R.modulate(x, s1, s0, idx)
    torch.jit.trace(lambda a: R.modulate(a, s1, s0, idx), (x,), check_trace = False)
    assert rowmod == []
