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


def test_a_triton_stub_without_jit_is_not_installed(rocm, monkeypatch):
    """Some Windows ROCm installs ship a ``triton`` module with no ``jit``: no install, no failing probe."""
    import types

    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    assert R.install(_model()) == 0


@pytest.mark.parametrize(
    "env, value",
    [
        ("UNSLOTH_H3_ROW_MOD_ROCM", "0"),
        ("UNSLOTH_H3_ROW_MOD_ROCM", "off"),
        ("UNSLOTH_H3_ROW_MOD", "0"),
    ],
)
def test_switching_off_after_install_runs_the_stock_math(rocm, monkeypatch, env, value):
    """The switch is read per call: an installed block falls back to the eager chain once it is off."""
    x, (s0, s1, s2, *_r), idx, out = R._probe("cpu", torch.bfloat16, 64, 5, rows = 9)
    monkeypatch.setattr(x.__class__, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(R, "verdict", lambda t: {"exact": True, "use": True})
    assert R._use(x, idx, s1, s0)
    monkeypatch.setenv(env, value)
    assert not R._use(x, idx, s1, s0)
    before = R.STATS["stock"]
    assert torch.equal(R.modulate(x, s1, s0, idx), R.reference_modulate(x, s1, s0, idx))
    assert torch.equal(
        R.gated_residual(x, s2, out, idx), R.reference_gated_residual(x, s2, out, idx)
    )
    assert R.STATS["stock"] == before + 2


def test_the_batched_race_verdict_is_keyed_on_the_row_mod_switch(rocm, monkeypatch):
    from core.inference import diffusion_batch_race
    from core.inference import diffusion_minimax_h3_image_batch_race as h3_race

    monkeypatch.setattr(diffusion_batch_race, "load_key", lambda state: "load")
    on = h3_race.verdict_key(None, 1024, 1024, 6, 4)
    monkeypatch.setenv("UNSLOTH_H3_ROW_MOD_ROCM", "0")
    off = h3_race.verdict_key(None, 1024, 1024, 6, 4)
    assert off == on + "#rmstock"


def _hip_compile(kernel, sig, const):
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip(reason = "this Triton has no cross-compile API")
    if "amd" not in getattr(triton.backends, "backends", {}):
        pytest.skip(reason = "this Triton ships no AMD backend to cross-compile for gfx1151")
    try:
        return triton.compile(
            ASTSource(kernel, sig, const),
            target = GPUTarget("hip", "gfx1151", 32),
            options = {"num_warps": 4, "enable_fp_fusion": False},
        )
    except Exception as exc:  # noqa: BLE001
        if "AttributeError" in type(exc).__name__ or "has no attribute" in str(exc):
            raise
        pytest.skip(f"no HIP toolchain here: {type(exc).__name__}")


@pytest.mark.parametrize("dt", ["bf16", "fp16"])
@pytest.mark.parametrize("which", [0, 1])
def test_the_hip_build_has_no_ptx_and_no_contraction(dt, which):
    import re

    kernel = R._kernels()[which]
    if which == 0:
        names = [
            "x_ptr",
            "scale_ptr",
            "shift_ptr",
            "idx_ptr",
            "y_ptr",
            "n_cols",
            "x_stride",
            "t_stride",
        ]
        ptrs = {"x_ptr", "scale_ptr", "shift_ptr", "y_ptr"}
    else:
        names = [
            "r_ptr",
            "gate_ptr",
            "o_ptr",
            "idx_ptr",
            "y_ptr",
            "n_cols",
            "r_stride",
            "o_stride",
            "t_stride",
        ]
        ptrs = {"r_ptr", "gate_ptr", "o_ptr", "y_ptr"}
    sig = {n: (f"*{dt}" if n in ptrs else "*i64" if n == "idx_ptr" else "i32") for n in names}
    const = {"BLOCK": R._BLOCK, "HIP": True}
    sig.update(dict.fromkeys(const, "constexpr"))
    compiled = _hip_compile(kernel, sig, const)
    llir = compiled.asm.get("llir", "")
    amdgcn = compiled.asm.get("amdgcn", "")
    assert "asm" not in llir.replace("asm.", "")  # no inline assembly reached the HIP build
    assert "llvm.fma" not in llir and "fmuladd" not in llir and not re.search(r"\bcontract\b", llir)
    assert not re.search(r"\bv_(?:dual_)?(?:fma|fmac|mad|mac|pk_fma)_f32", amdgcn)


@pytest.mark.parametrize("dtype, ok", [(torch.bfloat16, True), (torch.float16, False)])
def test_rocm_takes_bf16_only(rocm, monkeypatch, dtype, ok):
    x, (s0, s1, *_r), idx, _out = R._probe("cpu", dtype, 64, 5, rows = 9)
    monkeypatch.setattr(x.__class__, "is_cuda", property(lambda self: True))
    assert R._eligible(x, idx, s1, s0) is ok


def test_layouts_and_autograd_the_raw_kernels_cannot_honour_keep_the_stock_ops(monkeypatch):
    """The kernels read ``idx[row]`` at ``idx_ptr + row``, use one row stride for every table and record no
    autograd graph: a strided index view, tables with different row strides and grad-enabled inputs decline."""
    x, (s0, s1, s2, *_r), idx, out = R._probe("cpu", torch.bfloat16, 64, 5, rows = 9)
    monkeypatch.setattr(x.__class__, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(R, "verdict", lambda t: {"exact": True, "use": True})
    assert R._use(x, idx, s1, s0)
    wide = torch.stack([idx, torch.zeros_like(idx)], dim = 1)[:, 0]  # the same values, stride 2
    assert torch.equal(wide, idx) and wide.stride(0) == 2
    assert not R._use(x, wide, s1, s0)
    other = torch.cat([s0, s0], dim = 1)[:, : s0.shape[1]]  # same values, a different row stride
    assert other.stride(0) != s1.stride(0)
    assert not R._use(x, idx, s1, other)
    xg = x.clone().requires_grad_(True)
    assert not R._use(xg, idx, s1, s0)
    with torch.no_grad():
        assert R._use(xg, idx, s1, s0)
    launched = []
    monkeypatch.setattr(R, "_launch_gated", lambda *a: launched.append(1))
    og = out.clone().requires_grad_(True)
    y = R.gated_residual(x, s2, og, idx)
    assert launched == [] and y.requires_grad
