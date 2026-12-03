# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes' small batch 4-bit matmul for 2 to 16 decode rows: on ROCm only for the measured gfx1151, matched
by arch name (ROCm reports gfx versions as capabilities), bf16 included, UNSLOTH_BNB_GEMM_4BIT=0 off."""

import types

import pytest
import torch

U = pytest.importorskip("unsloth.kernels.utils")


def _device(
    monkeypatch,
    hip,
    arch = None,
    capability = None,
):
    monkeypatch.setattr(U, "_is_rocm_torch", lambda _torch: hip)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: types.SimpleNamespace(gcnArchName = arch),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.delenv("UNSLOTH_BNB_GEMM_4BIT", raising = False)


@pytest.mark.parametrize(
    "arch, ok",
    [
        ("gfx1151", True),
        ("gfx1151:sramecc-:xnack-", True),
        ("gfx1100", False),
        ("gfx942:sramecc+:xnack-", False),
        ("gfx1201", False),
    ],
)
def test_rocm_arch_name(monkeypatch, arch, ok):
    # gfx1151 reports capability (11, 5); the CUDA table must not be what decides.
    _device(monkeypatch, True, arch, (7, 5))
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


@pytest.mark.parametrize("capability, ok", [((7, 5), True), ((8, 0), False), ((11, 5), False)])
def test_cuda_capability_table_unchanged(monkeypatch, capability, ok):
    _device(monkeypatch, False, "gfx1151", capability)
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0)) is ok


def test_env_forces_any_arch(monkeypatch):
    _device(monkeypatch, True, "gfx1100", None)
    monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", "1")
    assert U._bnb_gemm_4bit_arch_ok(torch.device("cuda", 0))


def _setup(
    monkeypatch,
    hip,
    arch,
    capability,
    env = None,
):
    _device(monkeypatch, hip, arch, capability)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", None)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT_DTYPES", (torch.float16,))
    monkeypatch.setattr(U, "bnb", types.SimpleNamespace())
    monkeypatch.setattr(
        torch.ops, "bitsandbytes", types.SimpleNamespace(gemm_4bit = object()), raising = False
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with torch.no_grad():
        # A CPU tensor: the lazy setup runs, then the device check declines.
        assert not U._bnb_gemm_4bit_ok(torch.zeros(2, 1, 64, dtype = torch.bfloat16), None, None)
    return U._BNB_GEMM_4BIT, U._BNB_GEMM_4BIT_DTYPES


def test_setup_on_gfx1151_takes_bf16(monkeypatch):
    on, dtypes = _setup(monkeypatch, True, "gfx1151", (11, 5))
    assert on and torch.bfloat16 in dtypes and torch.float16 in dtypes


def test_setup_off_on_other_rocm_archs(monkeypatch):
    on, _ = _setup(monkeypatch, True, "gfx1100", (11, 0))
    assert not on


def test_kill_switch(monkeypatch):
    on, _ = _setup(monkeypatch, True, "gfx1151", (11, 5), env = "0")
    assert not on


def test_cuda_t4_dtypes_unchanged(monkeypatch):
    on, dtypes = _setup(monkeypatch, False, None, (7, 5))
    assert on and dtypes == (torch.float16,)
