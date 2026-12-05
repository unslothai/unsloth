# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's symmetric ("half") Gram Newton-Schulz (optimizers/muon_half_gram.py): dispatch by the measured per-card
table, kill switch, cuBLAS under CUDA graph capture, and fp64 parity with the cuBLAS path."""

import importlib.util
import os

import pytest
import torch

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)
CO = (3.4445, -4.7750, 2.0315)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_test_muon_half_gram_muon", os.path.join(_OPT, "muon.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Fake:
    """Stands in for a CUDA bfloat16 tensor in the dispatch decision (CPU-only hosts)."""

    def __init__(
        self,
        rows,
        dtype = torch.bfloat16,
        device = "cuda",
    ):
        self.dtype, self.device, self.rows = dtype, torch.device(device), rows

    def size(self, dim):
        assert dim == -2
        return self.rows


@pytest.mark.parametrize(
    "capability, rows, expected",
    [((8, 0), 2048, True), ((8, 0), 4096, True), ((8, 0), 1024, False), ((8, 9), 2048, True), ((8, 9), 1024, False),
     ((7, 5), 4096, False), ((8, 6), 4096, False), ((9, 0), 4096, False), ((10, 0), 4096, False), ((12, 0), 4096, False)],
)  # fmt: skip
def test_dispatch_follows_the_measured_table(monkeypatch, capability, rows, expected):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    assert M._use_half_gram(_Fake(rows), torch.bfloat16) is expected
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")  # kill switch
    assert M._use_half_gram(_Fake(rows), torch.bfloat16) is False
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")  # any card, any size
    assert M._use_half_gram(_Fake(rows), torch.bfloat16) is True


def test_dispatch_keeps_cublas_off_its_ground(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    assert M._use_half_gram(_Fake(4096), torch.bfloat16)
    assert not M._use_half_gram(_Fake(4096, torch.float16), torch.float16)  # T4 / fp16 NS
    assert not M._use_half_gram(_Fake(4096, torch.float32), torch.float32)
    assert not M._use_half_gram(_Fake(4096, device = "cpu"), torch.bfloat16)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert not M._use_half_gram(_Fake(4096), torch.bfloat16)  # ROCm unmeasured
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not M._use_half_gram(_Fake(4096), torch.bfloat16)  # inside a CUDA graph capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: None)  # no Triton
    assert not M._use_half_gram(_Fake(4096), torch.bfloat16)


def _ns64(X):
    Y = X.double()
    tall = Y.size(-2) > Y.size(-1)
    Y = Y.mT if tall else Y
    Y = Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True)
    for _ in range(5):
        A = Y @ Y.mT
        Y = CO[0] * Y + (CO[1] * A + CO[2] * A @ A) @ Y
    return Y.mT if tall else Y


needs_cuda_triton = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or importlib.util.find_spec("triton") is None,
    reason = "needs CUDA and Triton",
)


@needs_cuda_triton
@pytest.mark.parametrize(
    "shape", [(2048, 2048), (2048, 3072), (3072, 2048), (2, 2048, 2048), (3, 2112, 2304)]
)
def test_half_gram_matches_fp64_like_cublas(monkeypatch, shape):
    """Error vs an fp64 Newton-Schulz oracle is within cuBLAS's own (bf16 both), and the two paths agree."""
    M = _load()
    g = torch.Generator(device = "cuda").manual_seed(0)
    X = torch.randn(*shape, device = "cuda", dtype = torch.bfloat16, generator = g)
    ref = _ns64(X.float())

    def run(mode):
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", mode)
        before = M._HALF_GRAM_CALLS["triton"]
        if X.ndim == 2:
            out = M._zeropower_2d(X, CO, 5, 1e-7)
        else:
            out = M._zeropower_stack([X.clone()], CO, 5, 1e-7, torch.bfloat16, False, True)
        return out, M._HALF_GRAM_CALLS["triton"] - before

    cublas, n0 = run("0")
    half, n1 = run("force")
    assert (n0, n1) == (0, 1), "the half-Gram path did not run (or ran when switched off)"
    assert half.shape == cublas.shape == X.shape and half.dtype == torch.bfloat16
    e_cublas = (cublas.double() - ref).abs().max().item()
    e_half = (half.double() - ref).abs().max().item()
    assert e_half <= 1.5 * e_cublas + 1e-3, (e_half, e_cublas)
    assert (half.double() - cublas.double()).abs().max().item() < 2e-2


@needs_cuda_triton
def test_graph_capture_uses_cublas(monkeypatch):
    """Inside torch.cuda.graph capture the half-Gram is skipped (its autotune cannot be captured); replay is exact."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    X = torch.randn(2048, 2048, device = "cuda", dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    eager = M._zeropower_2d(X, CO, 5, 1e-7)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        M._zeropower_2d(X, CO, 5, 1e-7)  # warm cuBLAS / the allocator outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    before = M._HALF_GRAM_CALLS["triton"]
    with torch.cuda.graph(graph):
        out = M._zeropower_2d(X, CO, 5, 1e-7)
    assert M._HALF_GRAM_CALLS["triton"] == before
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
