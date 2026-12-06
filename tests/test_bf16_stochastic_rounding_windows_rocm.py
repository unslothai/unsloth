# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows ROCm keeps the float32-copy stochastic rounding path unless UNSLOTH_BF16_SR_FUSED=1; other hosts keep
the one-pass kernels. CPU only: the platform and torch.version.hip are patched."""

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "optimizers",
    "bf16_stochastic_rounding.py",
)


@pytest.fixture(scope = "module")
def sr():
    spec = importlib.util.spec_from_file_location("_bf16_sr_windows_rocm", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.triton is None:
        pytest.skip("triton did not import")
    return module


@pytest.mark.parametrize(
    "platform, hip, env, fused",
    [
        ("win32", "7.14.60850", None, False),
        ("win32", "7.14.60850", "1", True),
        ("win32", "7.14.60850", "0", False),
        ("win32", None, None, True),
        ("linux", "7.13.0", None, True),
        ("linux", None, None, True),
        ("linux", None, "0", False),
    ],
)
def test_fused_route_by_platform(sr, monkeypatch, platform, hip, env, fused):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sr.torch.version, "hip", hip, raising = False)
    if env is None:
        monkeypatch.delenv("UNSLOTH_BF16_SR_FUSED", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_BF16_SR_FUSED", env)
    assert sr._fused_enabled() is fused
    # The bitsandbytes one-pass route follows the same switch.
    monkeypatch.delenv("UNSLOTH_BF16_SR_FUSED_BNB", raising = False)
    assert sr._bnb_fused_enabled() is fused
