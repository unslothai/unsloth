# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Per-architecture NF4 GEMV row cap and the handoff to bitsandbytes gemm_4bit above it."""

import pytest
import torch

U = pytest.importorskip("unsloth.kernels.utils")


def _fresh(monkeypatch, arch):
    monkeypatch.setattr(U, "_GEMV_ROWS_CAP", {})
    monkeypatch.setattr(U, "_GEMV_ROWS_BNB_FROM", {})
    monkeypatch.setattr(U, "_GEMV_MAX_ROWS", 4)
    monkeypatch.setattr(torch.version, "hip", None)
    # Also drop the ROCm version tag: is_rocm_torch falls back to it.
    monkeypatch.setattr(
        torch.version, "__version__", str(torch.version.__version__).split("+")[0] + "+cu128"
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: arch)


@pytest.mark.parametrize(
    "arch, cap, bnb_from",
    [
        ((7, 5), 4, 5),
        ((8, 0), 2, 3),
        ((8, 9), 4, 5),
        ((12, 0), 4, 5),
        ((9, 0), 1, 2),
        ((10, 0), 1, 2),
    ],
)
def test_gemv_rows_cap_per_architecture(arch, cap, bnb_from, monkeypatch):
    _fresh(monkeypatch, arch)
    monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    assert U._gemv_rows_cap(torch.device("cuda", 0)) == cap
    assert U._GEMV_ROWS_BNB_FROM[0] == bnb_from


@pytest.mark.parametrize(
    "name, cap",
    [
        ("NVIDIA GeForce RTX 3070", 4),
        ("NVIDIA GeForce RTX 3060", 4),
        # Same chips, never measured: as before.
        ("NVIDIA A10G", 1),
        ("NVIDIA RTX A6000", 1),
    ],
)
def test_rtx_30_reads_packed_weights_for_up_to_4_answers(name, cap, monkeypatch):
    _fresh(monkeypatch, (8, 6))
    monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    assert U._gemv_rows_cap(torch.device("cuda", 0)) == cap
    assert U._GEMV_ROWS_BNB_FROM[0] == cap + 1


def test_gemv_rows_env_override_keeps_t4_batch_4_on_the_gemv(monkeypatch):
    _fresh(monkeypatch, (7, 5))
    monkeypatch.setenv("UNSLOTH_GEMV_MAX_ROWS", "4")
    assert U._gemv_rows_cap(torch.device("cuda", 0)) == 4
    assert U._GEMV_ROWS_BNB_FROM[0] == 5


@pytest.mark.parametrize("value", ["", " nope "])
def test_gemv_rows_empty_or_bad_env_override_falls_back_to_the_table(value, monkeypatch):
    _fresh(monkeypatch, (8, 0))
    monkeypatch.setenv("UNSLOTH_GEMV_MAX_ROWS", value)
    assert U._gemv_rows_cap(torch.device("cuda", 0)) == 2
    assert U._GEMV_ROWS_BNB_FROM[0] == 3


def test_rows_from_a_bnb_handoff_step_aside_when_the_bnb_gemm_applies(monkeypatch):
    _fresh(monkeypatch, (7, 5))
    monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    asked = []
    monkeypatch.setattr(U, "_bnb_gemm_4bit_ok", lambda X, W, q: asked.append(X.shape[0]) or True)
    monkeypatch.setattr(U, "_GEMV_ROWS_CAP", {None: 4})
    monkeypatch.setattr(U, "_GEMV_ROWS_BNB_FROM", {None: 4})
    X = torch.randn(4, 1, 64, dtype = torch.float16)
    assert U._gemv_rows(X, torch.empty(1, dtype = torch.uint8), object(), None) is None
    assert asked == [4]
