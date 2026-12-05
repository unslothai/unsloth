# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's symmetric ("half") Gram Newton-Schulz (optimizers/muon_half_gram.py): dispatch by the measured per-card
table, kill switch, cuBLAS under CUDA graph capture, and fp64 parity with the cuBLAS path."""

import importlib.util
import os
import sys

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
    # Registered like an import: torch.compile resolves a traced function's globals through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cuda_like(
    monkeypatch,
    M,
    name = "NVIDIA A100-SXM4-40GB",
    capturing = False,
):
    """CPU tensors stand in for CUDA ones in the dispatch decision (CPU-only hosts)."""
    monkeypatch.setattr(M, "_on_cuda", lambda Y: True)
    monkeypatch.setattr(M, "_capturing", lambda device: capturing)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: name)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()


def _wide(rows, dtype = torch.bfloat16):
    return torch.empty(rows, rows + 8, dtype = dtype)


@pytest.mark.parametrize(
    "name, rows, expected",
    [("NVIDIA A100-SXM4-40GB", 2048, True), ("NVIDIA A100 80GB PCIe", 4096, True), ("NVIDIA A100-SXM4-80GB", 1024, False),
     ("NVIDIA L4", 2048, True), ("NVIDIA L4", 1024, False), ("NVIDIA L40S", 4096, False), ("NVIDIA A30", 4096, False),
     ("NVIDIA GeForce RTX 4090", 4096, False), ("Tesla T4", 4096, False), ("NVIDIA H100 80GB HBM3", 4096, False),
     ("NVIDIA B200", 4096, False), ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4096, False)],
)  # fmt: skip
def test_dispatch_follows_the_measured_table(monkeypatch, name, rows, expected):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M, name)
    with torch.no_grad():
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is expected
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")  # kill switch
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is False
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")  # any card, any size
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is True


def test_dispatch_keeps_cublas_off_its_ground(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    Y = _wide(4096)
    with torch.no_grad():
        assert M._use_half_gram(Y, torch.bfloat16)
        assert not M._use_half_gram(_wide(4096, torch.float16), torch.float16)  # T4 / fp16 NS
        assert not M._use_half_gram(_wide(4096, torch.float32), torch.float32)
        assert not M._use_half_gram(
            torch.nn.Parameter(Y), torch.bfloat16
        )  # a subclass (DTensor, FakeTensor, ...)
        monkeypatch.setattr(M, "_compiling", lambda: True)  # inside torch.compile
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_compiling", lambda: False)

        class Passthrough(torch.overrides.TorchFunctionMode):
            def __torch_function__(
                self,
                func,
                types,
                args = (),
                kwargs = None,
            ):
                return func(*args, **(kwargs or {}))

        with Passthrough():  # an active torch function mode
            assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.version, "hip", "7.0")  # ROCm: unmeasured
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(M, "_capturing", lambda device: True)  # CUDA graph capture
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_capturing", lambda device: False)
        monkeypatch.setattr(M, "_half_gram_kernel", lambda: None)  # no Triton
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    assert not M._use_half_gram(
        Y.clone().requires_grad_(), torch.bfloat16
    )  # autograd: the kernel has no backward


def test_compiled_step_has_no_graph_break_from_the_dispatch(monkeypatch):
    """Under torch.compile the dispatch answers from _compiling() first: no untraceable call, fullgraph holds."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)

    def f(Y):
        return Y * 2 if M._use_half_gram(Y, torch.bfloat16) else Y + 1

    out = torch.compile(f, fullgraph = True, backend = "eager")(torch.ones(4, 4, dtype = torch.bfloat16))
    assert torch.equal(out, torch.full((4, 4), 2.0, dtype = torch.bfloat16))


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


def test_kernel_failure_falls_back_with_the_input_and_oom_propagates(monkeypatch):
    """A kernel that cannot compile or launch hands the input back (cuBLAS runs on it) and is not tried again;
    out of memory is raised, not swallowed into a permanent fallback."""
    M = _load()
    X = torch.randn(1, 8, 16)

    class Broken:
        @staticmethod
        def newton_schulz_sym(box, *a):
            Y = box.pop()
            box.append(Y)  # what muon_half_gram does when its first Gram fails
            raise RuntimeError("no Triton backend")

    class Oom:
        @staticmethod
        def newton_schulz_sym(box, *a):
            raise torch.cuda.OutOfMemoryError("oom")

    monkeypatch.setattr(M, "_HALF_GRAM_BROKEN", [])
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: Oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        M._half_gram_ns([X], (3.4445, -4.775, 2.0315), 5)
    assert M._HALF_GRAM_BROKEN == []
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: Broken)
    box = [X]
    assert M._half_gram_ns(box, (3.4445, -4.775, 2.0315), 5) is None
    assert box and box[0] is X and M._HALF_GRAM_BROKEN
