# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton < 3.3 aborts the process lowering tl.dot for sm_100 / sm_120 (CPU: capability and version faked)."""

import pytest
import torch

IL = pytest.importorskip("unsloth.kernels.int8_lora")
SL = pytest.importorskip("unsloth.kernels.rocm_skinny_linear")


def _fake(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
    # A faked NVIDIA capability: on a ROCm torch the int8 base refuses before reading it.
    monkeypatch.setattr(IL, "is_rocm_torch", lambda *a, **k: False)


@pytest.mark.skipif(IL.triton is None, reason = "needs Triton")
@pytest.mark.parametrize("cap", [(10, 0), (12, 0)])
@pytest.mark.parametrize("version", [(3, 0), (3, 2)])
def test_int8_blackwell_refused_below_triton_3_3(monkeypatch, cap, version):
    _fake(monkeypatch, cap)
    monkeypatch.setattr(IL, "_triton_version", lambda: version)
    assert IL.int8_lora_supported(torch.device("cuda", 0)) is not None


@pytest.mark.skipif(IL.triton is None, reason = "needs Triton")
@pytest.mark.parametrize(
    "cap,version", [((8, 0), (3, 0)), ((8, 9), (3, 2)), ((10, 0), (3, 3)), ((12, 0), (3, 8))]
)
def test_int8_supported_otherwise(monkeypatch, cap, version):
    _fake(monkeypatch, cap)
    monkeypatch.setattr(IL, "_triton_version", lambda: version)
    assert IL.int8_lora_supported(torch.device("cuda", 0)) is None


@pytest.mark.parametrize(
    "cap,version,expected",
    [
        ((10, 0), (3, 2), False),
        ((12, 0), (3, 0), False),
        ((10, 0), (3, 3), True),
        ((12, 0), (3, 8), True),
        ((9, 0), (3, 2), True),
        ((8, 9), (3, 0), True),
    ],
)
def test_skinny_all_blackwell_needs_triton_3_3(monkeypatch, cap, version, expected):
    if SL.triton is None or SL._HIP:
        pytest.skip("needs the CUDA Triton build of the skinny decode linear")
    _fake(monkeypatch, cap)
    monkeypatch.setattr(SL, "_CUDA_ENV", "all")
    monkeypatch.setattr(SL, "_SUPPORTED", {})
    monkeypatch.setattr(SL, "_triton_version", lambda: version, raising = False)
    assert SL.skinny_linear_supported(torch.device("cuda", 0)) is expected


# Triton 3.3.0 (pinned by the torch 2.7.0 wheel) admits sm_100 but still fails the tl.dot build for sm_110 / sm_12x.
@pytest.mark.skipif(IL.triton is None, reason = "needs Triton")
@pytest.mark.parametrize(
    "cap,version,refused",
    [
        ((12, 0), (3, 3, 0), True),
        ((12, 1), (3, 3, 0), True),
        ((11, 0), (3, 3, 0), True),
        ((12, 0), (3, 3, 1), False),
        ((10, 0), (3, 3, 0), False),
    ],
)
def test_int8_sm12x_needs_triton_3_3_1(monkeypatch, cap, version, refused):
    _fake(monkeypatch, cap)
    monkeypatch.setattr(IL, "_triton_version", lambda: version)
    reason = IL.int8_lora_supported(torch.device("cuda", 0))
    assert (reason is not None) is refused
    if refused:
        assert "3.3.1" in reason


@pytest.mark.parametrize(
    "cap,version,expected",
    [((12, 0), (3, 3, 0), False), ((12, 0), (3, 3, 1), True), ((10, 0), (3, 3, 0), True)],
)
def test_skinny_all_sm12x_needs_triton_3_3_1(monkeypatch, cap, version, expected):
    if SL.triton is None or SL._HIP:
        pytest.skip("needs the CUDA Triton build of the skinny decode linear")
    _fake(monkeypatch, cap)
    monkeypatch.setattr(SL, "_CUDA_ENV", "all")
    monkeypatch.setattr(SL, "_SUPPORTED", {})
    monkeypatch.setattr(SL, "_triton_version", lambda: version)
    assert SL.skinny_linear_supported(torch.device("cuda", 0)) is expected


@pytest.mark.parametrize("module", [IL, SL])
@pytest.mark.parametrize(
    "text,parsed",
    [("3.3.0", (3, 3, 0)), ("3.3.1", (3, 3, 1)), ("3.8", (3, 8, 0)), ("3.4.0+git1a2b", (3, 4, 0))],
)
def test_triton_version_reads_the_patch_level(monkeypatch, module, text, parsed):
    if module.triton is None:
        pytest.skip("needs Triton")
    monkeypatch.setattr(module.triton, "__version__", text)
    assert module._triton_version() == parsed
