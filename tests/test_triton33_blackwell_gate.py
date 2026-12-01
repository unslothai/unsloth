# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton < 3.3 aborts the whole process (a C++ assert in AccelerateMatmul, past any try / except) lowering
tl.dot for sm_100 / sm_120, so the int8 LoRA base and the =all skinny decode linear refuse those devices there
(CPU only: capability and Triton version are faked)."""

import pytest
import torch

IL = pytest.importorskip("unsloth.kernels.int8_lora")
SL = pytest.importorskip("unsloth.kernels.rocm_skinny_linear")


def _fake(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)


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
