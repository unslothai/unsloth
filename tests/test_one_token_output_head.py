# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The output head for one answer: a one-row matrix product on the Radeon where the matrix-vector product was measured
slow, the matrix-vector product elsewhere, and the same logits."""

import time
import types

import pytest
import torch
from real_accelerator import has_real_cuda

import unsloth  # noqa: F401
from unsloth.kernels import hip_runtime
from unsloth.models import llama


@pytest.fixture(autouse = True)
def fresh():
    cached = llama._head_as_gemm
    cached.cache_clear()
    yield
    cached.cache_clear()


def _decode(head, hidden):
    config = types.SimpleNamespace(torch_dtype = torch.float32, dtype = torch.float32)
    with torch.no_grad():
        return llama._decode_logits(types.SimpleNamespace(lm_head = head, config = config), hidden)


@pytest.mark.parametrize("gemm", [True, False])
def test_same_logits_either_way(monkeypatch, gemm):
    calls, mv = [], torch.mv
    monkeypatch.setattr(torch, "mv", lambda *a, **k: calls.append(1) or mv(*a, **k))
    monkeypatch.setattr(llama, "_head_as_gemm", lambda device: gemm)
    head = torch.nn.Linear(64, 300, bias = False)
    hidden = torch.randn(1, 1, 64)
    logits = _decode(head, hidden)
    assert logits.shape == (1, 1, 300) and len(calls) == (not gemm)
    torch.testing.assert_close(logits, head(hidden).detach())


def test_which_cards(monkeypatch):
    card = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert not llama._head_as_gemm(card)  # NVIDIA
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising = False)
    for arch, want in (
        ("gfx1151", True),
        ("gfx1201", False),
        ("gfx1100", False),
        ("gfx90a", False),
    ):
        llama._head_as_gemm.cache_clear()
        monkeypatch.setattr(hip_runtime, "arch", lambda index, name = arch: name)
        assert llama._head_as_gemm(card) is want
    llama._head_as_gemm.cache_clear()
    monkeypatch.setattr(hip_runtime, "arch", lambda index: "gfx1151")
    monkeypatch.setenv("UNSLOTH_ROCM_HEAD_GEMM", "0")
    assert not llama._head_as_gemm(card)
    assert not llama._head_as_gemm(torch.device("cpu"))


@pytest.mark.skipif(torch.version.hip is None or not has_real_cuda(), reason = "needs a Radeon")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_on_a_radeon(dtype):
    if not llama._head_as_gemm(torch.device("cuda", 0)):
        pytest.skip("this card keeps the matrix-vector product")
    head = torch.randn(151936, 1024, device = "cuda", dtype = dtype)
    x = torch.randn(1, 1, 1024, device = "cuda", dtype = dtype)
    want = head.float() @ x.float().ravel()
    got = llama.one_token_logits(head, x)
    assert got.shape == (1, 1, 151936) and got.dtype is dtype
    assert (got.float().ravel() - want).norm() / want.norm() < 3e-3

    def seconds(call):
        call()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            call()
        torch.cuda.synchronize()
        return time.perf_counter() - start

    new = min(seconds(lambda: llama.one_token_logits(head, x)) for _ in range(3))
    old = min(seconds(lambda: torch.mv(head, x.ravel())) for _ in range(3))
    print(f"head: matrix-vector {old * 50:.2f} ms, one-row matrix {new * 50:.2f} ms")
    assert new < 1.1 * old
