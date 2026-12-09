# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""ROCm reports gfx versions as CUDA capabilities (gfx1151 -> 11.5, gfx1201 -> 12.0, gfx1030 -> 10.3): the Blackwell
gates for MXFP8 / NVFP4 must not read them as sm_100+ / sm_120."""

from __future__ import annotations

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_comfy_block as cb  # noqa: E402
import core.inference.diffusion_nvfp4_ops as ops  # noqa: E402
import core.inference.diffusion_nvfp4_protect as protect  # noqa: E402
import core.inference.rocm_bf16 as rocm_bf16  # noqa: E402

# (capability, gcnArchName) as ROCm torch reports them
ROCM_CARDS = [
    ((11, 5), "gfx1151"),
    ((12, 0), "gfx1201:xnack-"),
    ((10, 3), "gfx1030"),
    ((12, 0), ""),
]


def _target(device = "cuda:0"):
    return types.SimpleNamespace(torch_device = device, dtype = torch.bfloat16)


def _fake_gpu(
    monkeypatch,
    capability,
    *,
    rocm,
    arch = "",
):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: rocm)
    props = types.SimpleNamespace(gcnArchName = arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    cb.reset_probe_cache()
    ops.reset_preflight_cache()
    monkeypatch.delenv(ops.NVFP4_BACKEND_ENV, raising = False)
    monkeypatch.delenv(protect.PROTECT_STEPS_ENV, raising = False)
    yield
    cb.reset_probe_cache()
    ops.reset_preflight_cache()


def _count_probe(monkeypatch):
    calls = {"randn": 0, "scaled_mm": 0}

    def randn(*_a, **_k):
        calls["randn"] += 1
        raise RuntimeError("probe tensor allocated")

    def scaled_mm(*_a, **_k):
        calls["scaled_mm"] += 1
        raise RuntimeError("probe GEMM ran")

    monkeypatch.setattr(torch, "randn", randn)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm, raising = False)
    return calls


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason = "torch has no float8_e8m0fnu")
@pytest.mark.parametrize("capability, arch", ROCM_CARDS)
def test_mxfp8_probe_never_runs_on_rocm_without_mx_gemm(monkeypatch, capability, arch):
    _fake_gpu(monkeypatch, capability, rocm = True, arch = arch)
    calls = _count_probe(monkeypatch)
    for _ in range(3):
        reason = cb.mxfp8_runtime_reason(_target())
        assert reason and "ROCm" in reason
        assert cb.comfy_block_backend("mxfp8", _target(), "krea-2")[0] is None
    assert calls == {"randn": 0, "scaled_mm": 0}
    assert cb._MX_PROBE == {}


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason = "torch has no float8_e8m0fnu")
def test_mxfp8_rocm_mx_arch_keeps_its_probe(monkeypatch):
    # gfx1250 has torch's ROCm MX GEMM: the on-device probe still decides; gfx950 (9.5) stays below the sm gate
    _fake_gpu(monkeypatch, (12, 5), rocm = True, arch = "gfx1250")
    calls = _count_probe(monkeypatch)
    assert "probe tensor allocated" in cb.mxfp8_runtime_reason(_target()) and calls["randn"] == 1
    _fake_gpu(monkeypatch, (9, 5), rocm = True, arch = "gfx950:sramecc+:xnack-")
    assert "sm_95" in cb.mxfp8_runtime_reason(_target()) and calls["randn"] == 1


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason = "torch has no float8_e8m0fnu")
@pytest.mark.parametrize("capability", [(10, 0), (12, 0)])
def test_mxfp8_probe_still_runs_on_nvidia_blackwell(monkeypatch, capability):
    _fake_gpu(monkeypatch, capability, rocm = False)
    calls = _count_probe(monkeypatch)
    reason = cb.mxfp8_runtime_reason(_target())
    assert "probe tensor allocated" in reason and calls["randn"] == 1


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason = "torch has no float8_e8m0fnu")
def test_mxfp8_nvidia_pre_blackwell_reason_unchanged(monkeypatch):
    _fake_gpu(monkeypatch, (9, 0), rocm = False)
    calls = _count_probe(monkeypatch)
    assert "sm_90" in cb.mxfp8_runtime_reason(_target())
    assert calls["randn"] == 0


def _stub_flashinfer(monkeypatch, capability):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    seen = {"import": 0, "preflight": 0}

    def available():
        seen["import"] += 1
        return True, "0.6.6"

    def preflight(device = None, **_k):
        seen["preflight"] += 1
        return {"ok": True, "capability": capability, "name": "stub", "reason": "ok"}

    monkeypatch.setattr(ops, "_flashinfer_available", available)
    monkeypatch.setattr(ops, "_device_capability", lambda device = None: capability)
    monkeypatch.setattr(ops, "nvfp4_preflight", preflight)
    return seen


@pytest.mark.parametrize("capability", [(11, 5), (12, 0), (10, 3)])
def test_nvfp4_never_selects_flashinfer_on_rocm(monkeypatch, capability):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    seen = _stub_flashinfer(monkeypatch, capability)
    backend, reason = ops._resolve_backend(0)
    assert backend == ops.BACKEND_TORCHAO and "ROCm" in reason
    assert seen == {"import": 0, "preflight": 0}
    assert cb.comfy_block_backend("nvfp4", _target(), "krea-2")[0] is None


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 0)])
def test_nvfp4_nvidia_caps_still_select_flashinfer(monkeypatch, capability):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    _stub_flashinfer(monkeypatch, capability)
    assert ops._resolve_backend(0)[0] == ops.BACKEND_FLASHINFER


@pytest.mark.parametrize("capability", [(10, 3), (10, 1)])
def test_protect_default_is_off_on_rocm_gfx10(monkeypatch, capability):
    _fake_gpu(monkeypatch, capability, rocm = True)
    assert protect.default_model_spec(0) == ""


def test_protect_default_unchanged_on_nvidia_blackwell(monkeypatch):
    _fake_gpu(monkeypatch, (10, 0), rocm = False)
    assert protect.default_model_spec(0) == protect.DEFAULT_MODEL_SPEC
    _fake_gpu(monkeypatch, (12, 0), rocm = False)
    assert protect.default_model_spec(0) == ""
