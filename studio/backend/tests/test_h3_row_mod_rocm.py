# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 per-row AdaLN kernels on ROCm (video_minimax_h3_rowmod): the gate lets ROCm in (with its own kill
switch), the ROCm build carries no PTX and launches without FP fusion, and the ROCm kernel form (run through the
Triton interpreter on CPU) is bit-identical to the eager chain."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import video_minimax_h3_rowmod as R  # noqa: E402


@pytest.fixture(autouse = True)
def _no_probe_store(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    monkeypatch.delenv("UNSLOTH_H3_ROW_MOD", raising = False)
    monkeypatch.delenv("UNSLOTH_H3_ROW_MOD_ROCM", raising = False)


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(R, "is_rocm_torch", lambda t: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


_PUBLISHED = ("_mul_rn", "_add_rn", "tl")


@pytest.fixture
def fresh_kernels():
    """A fresh ``_kernels`` build (and its published module globals) for this test only, dropped afterwards."""

    def _drop():
        R._kernels.cache_clear()
        for name in _PUBLISHED:
            R.__dict__.pop(name, None)

    _drop()
    yield
    _drop()


def _model():
    import _minimax_h3_image_tiny as tiny

    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(0)
    model = h3i.transformer_class()(**cfg).eval()
    tiny.randomize(model, 0)
    return model


def test_install_engages_on_rocm(rocm):
    pytest.importorskip("triton")
    model = _model()
    n = R.install(model)
    assert n == len(model.transformer_blocks) > 0
    assert R.uninstall(model) == n


def test_rocm_kill_switch_keeps_the_stock_forward(rocm, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("UNSLOTH_H3_ROW_MOD_ROCM", "0")
    assert R.install(_model()) == 0
    assert R.rocm_refused(torch)


def test_rocm_switch_does_not_touch_cuda(monkeypatch):
    monkeypatch.setattr(R, "is_rocm_torch", lambda t: False)
    monkeypatch.setenv("UNSLOTH_H3_ROW_MOD_ROCM", "0")
    assert not R.rocm_refused(torch)
    assert R._launch_opts() == {}


def test_rocm_launches_without_fp_fusion(rocm):
    assert R._launch_opts() == {"HIP": True, "enable_fp_fusion": False}


def test_the_rocm_launch_takes_the_ptx_free_branch(monkeypatch):
    """The kernels' HIP constexpr selects plain fp32 ops; only ROCm launches set it, CUDA keeps the PTX default."""
    import inspect

    pytest.importorskip("triton")
    mod, gated = R._kernels()
    for k in (mod, gated):
        assert inspect.signature(k.fn).parameters["HIP"].default is False
    monkeypatch.setattr(R, "is_rocm_torch", lambda t: True)
    assert R._launch_opts()["HIP"] is True
    monkeypatch.setattr(R, "is_rocm_torch", lambda t: False)
    assert "HIP" not in R._launch_opts()


# float16 only: the Triton 3.x interpreter casts fp32 -> bf16 by truncation (7.546875 -> 7.53125), unlike a GPU
# build; bf16 is covered on the card by the runtime bit-exact check and the GPU correctness run.
@pytest.mark.parametrize("dtype", [torch.float16])
def test_rocm_kernel_form_is_bit_exact_in_the_interpreter(rocm, monkeypatch, fresh_kernels, dtype):
    """The ROCm kernels, run by the Triton interpreter on CPU, equal the eager chain on the probe's edge cases."""
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for seed in (21, 22):
        x, (s0, s1, s2, *_r), idx, out = R._probe("cpu", dtype, 192, seed, rows = 37)
        assert torch.equal(R._launch_modulate(x, s1, s0, idx), R.reference_modulate(x, s1, s0, idx))
        assert torch.equal(
            R._launch_gated(x, s2, out, idx), R.reference_gated_residual(x, s2, out, idx)
        )
