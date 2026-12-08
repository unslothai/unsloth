# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's Gram-space Newton-Schulz on CUDA (UNSLOTH_MUON_GRAM_NS): the restarted Gram recurrence equals the direct
iteration in fp64, dispatch (aspect, card table, replicas, kill switch), failure fallback, and on a real GPU fp64
oracle error within the direct bfloat16 path's own."""

import importlib.util
import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)
CO = (3.4445, -4.7750, 2.0315)


def _load():
    name = "_test_muon_gram_ns_muon"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _kernel_module():
    pytest.importorskip("triton")
    name = "_test_muon_gram_ns_kernel"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon_half_gram.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _torch_sym_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
    W = None,
):
    W = X if W is None else W
    out = alpha * torch.bmm(X, W.mT)
    return out if Y is None else out + beta * Y


def _ns64(X, steps = 5):
    Y = X.double()
    tall = Y.size(-2) > Y.size(-1)
    Y = Y.mT if tall else Y
    Y = Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True)
    for _ in range(steps):
        A = Y @ Y.mT
        Y = CO[0] * Y + (CO[1] * A + CO[2] * A @ A) @ Y
    return Y.mT if tall else Y


def _cuda_like(
    monkeypatch,
    M,
    name = "NVIDIA L4",
):
    monkeypatch.setattr(M, "_on_cuda", lambda Y: True)
    monkeypatch.setattr(M, "_capturing", lambda device: False)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: name)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()


@pytest.mark.parametrize("blocks", [(3, 2), (2, 3), (5,), (1, 1, 1, 1, 1), (2, 2, 1)])
@pytest.mark.parametrize("shape", [(1, 12, 40), (3, 16, 24)])
def test_restarted_gram_recurrence_equals_direct_newton_schulz_in_fp64(monkeypatch, blocks, shape):
    """The algebra: Q / R updates with the a I folded into the epilogues give the direct iterate exactly."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(*shape, generator = g, dtype = torch.float64)
    X = X / torch.linalg.vector_norm(X, dim = (-2, -1), keepdim = True)
    out = kernel.gram_newton_schulz_sym([X.clone()], CO, blocks, inner = torch.float64)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, _ns64(X, sum(blocks)), rtol = 1e-9, atol = 1e-9)


def test_blocks_restart_every_three_steps():
    M = _load()
    assert M._gram_gpu_blocks(5) == (3, 2)
    assert M._gram_gpu_blocks(3) == (3,)
    assert M._gram_gpu_blocks(7) == (3, 3, 1)
    assert M._gram_gpu_blocks(1) == (1,)


def test_dispatch(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    wide = torch.empty(1, 2048, 6144, dtype = torch.bfloat16)
    with torch.no_grad():
        assert M._use_gram_gpu(wide, torch.bfloat16, 5)
        assert M._use_gram_gpu(torch.empty(2048, 3072, dtype = torch.bfloat16), torch.bfloat16, 5)
        # Square-ish: no FLOP saving over the direct half-Gram.
        assert not M._use_gram_gpu(torch.empty(2048, 3000, dtype = torch.bfloat16), torch.bfloat16, 5)
        # Under the card's work gate (L4), and a short side under the tile floor however many experts.
        assert not M._use_gram_gpu(torch.empty(512, 2048, dtype = torch.bfloat16), torch.bfloat16, 5)
        assert not M._use_gram_gpu(
            torch.empty(512, 128, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )
        assert not M._use_gram_gpu(wide, torch.float32, 5)
        assert not M._use_gram_gpu(wide.float(), torch.float32, 5)
        assert not M._use_gram_gpu(wide, torch.bfloat16, 0)
        monkeypatch.setattr(
            M, "_replica_ranks", lambda: True
        )  # DDP replicas keep the agreed direct path
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setattr(M, "_replica_ranks", lambda: False)
        monkeypatch.setattr(M, "_compiling", lambda: True)
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setattr(M, "_compiling", lambda: False)
        for off in ("0", "false", "off"):
            monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", off)
            assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
        monkeypatch.setenv(
            "UNSLOTH_MUON_HALF_GRAM", "0"
        )  # the half-Gram switch turns both kernels off
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)


def _work(count, m, n):
    return count * m * m * n


@pytest.mark.parametrize(
    "name", ["NVIDIA L4", "NVIDIA A100-SXM4-80GB", "NVIDIA RTX PRO 6000 Blackwell Server Edition"]
)
def test_work_gate_takes_expert_stacks(monkeypatch, name):
    """Below the half-Gram row gate a stack takes the Gram-space path once count * m * m * n reaches the card's
    measured minimum; one expert alone does not. Unlisted cards keep the current path."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M, name)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    words = set(name.replace("-", " ").split())
    floor = next(w for names, w in M._GRAM_GPU_MIN_WORK if words.issuperset(names))
    for m, n in ((768, 2048), (512, 2048), (1024, 4096)):
        enough = -(-floor // _work(1, m, n))
        with torch.no_grad():
            assert M._use_gram_gpu(
                torch.empty(enough, m, n, dtype = torch.bfloat16), torch.bfloat16, 5
            )
            if enough > 1:
                small = torch.empty(enough - 1, m, n, dtype = torch.bfloat16)
                assert not M._use_gram_gpu(small, torch.bfloat16, 5)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "NVIDIA H100 80GB HBM3")
    with torch.no_grad():
        assert not M._use_gram_gpu(
            torch.empty(64, 768, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )
    # "RTX 6000 Ada" shares a word with the listed Blackwell card but is a different card.
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda index = None: "NVIDIA RTX 6000 Ada Generation"
    )
    with torch.no_grad():
        assert not M._use_gram_gpu(
            torch.empty(64, 768, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )


def test_gram_stack_cap(monkeypatch):
    """On a small card the 8 MB cap holds 2 experts of 768 x 2048; shapes the Gram-space path can take get the
    larger cap, so a stack carries enough work. Others (square, too thin, kill switches, CPU) keep the usual cap."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    bf16 = torch.bfloat16
    per = lambda m, n, **kw: M._per_stack(cuda, m, n, bf16, bf16, **kw)
    gram = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    assert per(768, 2048) == per(2048, 768) == gram
    assert _work(gram, 768, 2048) >= dict(M._GRAM_GPU_MIN_WORK)[("L4",)]
    assert per(768, 2048, gram = False) == 2
    assert per(1024, 1024) == 4  # square: no Gram-space saving
    assert per(128, 2048) == M._SMALL_GPU_STACK_BYTES // (128 * 2048 * 2)
    assert M._per_stack(
        cuda, 768, 2048, torch.float16, torch.float32
    ) == M._SMALL_GPU_STACK_BYTES // (768 * 2048 * 4)
    assert M._per_stack(torch.device("cpu"), 768, 2048, bf16, bf16) == 2
    for env, off in (("UNSLOTH_MUON_GRAM_NS", "0"), ("UNSLOTH_MUON_HALF_GRAM", "0")):
        monkeypatch.setenv(env, off)
        assert per(768, 2048) == 2
        monkeypatch.delenv(env)
    # A full Gram-cap stack of an eligible shape clears the small card's work gate.
    for m in (256, 512, 768, 1024, 1536):
        count = M._GRAM_GPU_STACK_BYTES // (m * 4 * m * 2)
        assert _work(count, m, 4 * m) >= dict(M._GRAM_GPU_MIN_WORK)[("L4",)]


def test_chunk_layout_stacks_experts_for_the_gram_path(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    monkeypatch.setattr(M, "_ns_dtype", lambda device, ns_dtype: torch.bfloat16)
    grads = [M._Matrix((128, 768, 2048), torch.device("cuda", 0))]
    counts = [c[1] for c in M._chunk_layout(grads, None)]
    gram = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    assert sum(counts) == 128 and max(counts) == gram
    assert max(c[1] for c in M._chunk_layout(grads, None, gram = False)) == 2


def _on_cpu(monkeypatch, M, kernel, gram):
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: kernel)
    monkeypatch.setattr(M, "_HALF_GRAM_BROKEN", [])
    monkeypatch.setattr(kernel, "sym_gram", gram)


@pytest.mark.parametrize("shape", [(16, 40), (40, 16), (2, 16, 40), (2, 40, 16)])
def test_wide_and_tall_inputs_route_through_the_gram_path(monkeypatch, shape):
    """2-D and stacked, wide and tall (transposed in): same result as the fp64 oracle to float16 precision."""
    M = _load()
    kernel = _kernel_module()
    _on_cpu(monkeypatch, M, kernel, _torch_sym_gram)
    X = torch.randn(*shape, generator = torch.Generator().manual_seed(1))
    before = M._GRAM_GPU_CALLS["triton"]
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X.to(torch.bfloat16), CO, 5, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + 1
    assert out.shape == X.shape and out.dtype == torch.bfloat16
    ref = _ns64(X.to(torch.bfloat16))
    assert (out.double() - ref).norm() / ref.norm() < 3e-2


@pytest.mark.parametrize("fail", ["gram", "epilogue", "gram_oom", "epilogue_oom"])
def test_first_kernel_failure_hands_the_input_back(monkeypatch, fail):
    """A compile / tune failure in either specialization before the input is consumed: the direct path runs on the
    untouched input and gives the kill-switch result bit for bit."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 40, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(2))
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    error = torch.cuda.OutOfMemoryError if fail.endswith("oom") else RuntimeError
    calls = []

    def gram(
        X,
        Y = None,
        **kwargs,
    ):
        calls.append(Y is not None)
        if (Y is not None) == fail.startswith("epilogue"):
            raise error("injected")
        return _torch_sym_gram(X, Y, **kwargs)

    _on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    monkeypatch.setattr(M, "_use_half_gram", lambda Y, dtype: True)
    real_half = M._half_gram_ns
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)  # the direct fallback: cuBLAS
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    assert real_half is not None
    assert torch.equal(out, expected)
    assert calls == ([False] if fail.startswith("gram") else [False, True])
    assert bool(M._HALF_GRAM_BROKEN) is not fail.endswith("oom")


_skip_no_cuda_triton = pytest.mark.skipif(
    not has_real_cuda()
    or torch.version.hip is not None
    or importlib.util.find_spec("triton") is None,
    reason = "needs CUDA and Triton",
)


def needs_cuda_triton(fn):
    return pytest.mark.gpu(_skip_no_cuda_triton(fn))


def _spectrum(m, n, kind, g):
    U, _ = torch.linalg.qr(torch.randn(m, m, generator = g, device = "cuda", dtype = torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator = g, device = "cuda", dtype = torch.float64))
    if kind == "power":
        s = torch.arange(1, m + 1, device = "cuda", dtype = torch.float64) ** -1.0
    elif kind == "steep":
        s = torch.logspace(0, -6, m, device = "cuda", dtype = torch.float64)
    else:
        s = torch.cat(
            [torch.ones(16, device = "cuda", dtype = torch.float64), torch.full((m - 16,), 1e-3, device = "cuda", dtype = torch.float64)]
        )  # fmt: skip
    return (U * s) @ V.T


@needs_cuda_triton
@pytest.mark.parametrize("kind", ["gauss", "power", "steep", "lowrank"])
@pytest.mark.parametrize(
    "shape",
    [(2048, 6144), (6144, 2048), (2, 2048, 3072), (8, 768, 2048), (8, 2048, 768), (16, 512, 2048)],
)
def test_gram_matches_fp64_within_the_direct_paths_error(monkeypatch, kind, shape):
    M = _load()
    g = torch.Generator(device = "cuda").manual_seed(0)
    if kind == "gauss":
        X64 = torch.randn(*shape, generator = g, device = "cuda", dtype = torch.float64)
    else:
        m, n = min(shape[-2:]), max(shape[-2:])
        X64 = torch.stack(
            [_spectrum(m, n, kind, g) for _ in range(shape[0] if len(shape) == 3 else 1)]
        )
        X64 = X64 if shape[-2] <= shape[-1] else X64.mT
        X64 = X64.reshape(shape)
    ref = _ns64(X64)
    X = X64.to(torch.bfloat16)

    def run(gram, half):
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", gram)
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", half)
        before = M._GRAM_GPU_CALLS["triton"]
        with torch.no_grad():
            out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
        return out, M._GRAM_GPU_CALLS["triton"] - before

    direct, n0 = run("0", "force")
    gram, n1 = run("1", "force")
    assert (n0, n1) == (0, 1), "the Gram path did not run (or ran when switched off)"
    assert gram.shape == X.shape and gram.dtype == torch.bfloat16
    e_direct = ((direct.double() - ref).norm() / ref.norm()).item()
    e_gram = ((gram.double() - ref).norm() / ref.norm()).item()
    assert e_gram <= 1.25 * e_direct + 2e-3, (e_gram, e_direct)


@needs_cuda_triton
def test_expert_stack_takes_the_gram_path_by_default(monkeypatch):
    """Default switches on a listed card: a full stack of 768 x 2048 experts runs the Gram-space path (its fp64
    error within the cuBLAS path's), one expert alone keeps the direct path."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    if M._gram_gpu_min_work(torch.device("cuda", 0)) is None:
        pytest.skip("card not on the Gram-space work table")
    count = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    X64 = torch.randn(
        count,
        768,
        2048,
        generator = torch.Generator(device = "cuda").manual_seed(0),
        device = "cuda",
        dtype = torch.float64,
    )
    ref = _ns64(X64)
    X = X64.to(torch.bfloat16)
    before = M._GRAM_GPU_CALLS["triton"]
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
        M.zeropower_via_newtonschulz(X[0], CO, 5, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + 1
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        direct = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    err = lambda Y: ((Y.double() - ref).norm(dim = (-2, -1)) / ref.norm(dim = (-2, -1))).max().item()
    assert err(out) <= 1.25 * err(direct) + 2e-3, (err(out), err(direct))


@needs_cuda_triton
def test_sym_gram_second_operand_defaults_to_the_first():
    kernel = _kernel_module()
    X = torch.randn(2, 256, 512, device = "cuda", dtype = torch.bfloat16)
    assert torch.equal(kernel.sym_gram(X), kernel.sym_gram(X, W = X))
    A = kernel.sym_gram(X).float()
    P = (A @ A).to(torch.bfloat16)  # commuting symmetric pair
    out = kernel.sym_gram(P, A.to(torch.bfloat16), alpha = 1.0, beta = 0.5, W = A.to(torch.bfloat16))
    ref = P.float() @ A + 0.5 * A
    assert (out.float() - ref).abs().max() / ref.abs().max() < 2e-2


def test_replica_tile_agreement_ignores_float16_gram_space_entries():
    """A rank that ran the Gram-space path on an owned stack holds float16 tuner entries under the same shape
    prefix: the replica agreement must read and pin only the bfloat16 entries."""
    M = _load()

    class _Syrk:
        configs = ["c0", "c1", "c2"]
        cache = {
            (2048, 6144, 1, False, "torch.float16", "torch.float16"): "c2",
            (2048, 6144, 1, False, "torch.bfloat16", "torch.bfloat16"): "c1",
        }

    class _Kernel:
        _syrk = _Syrk()

    key = (2048, 6144, 1, False)
    assert M._half_gram_config(_Kernel, key) == 1
    assert M._pin_half_gram_config(_Kernel, key, 0)
    assert _Syrk.cache[(2048, 6144, 1, False, "torch.bfloat16", "torch.bfloat16")] == "c0"
    assert _Syrk.cache[(2048, 6144, 1, False, "torch.float16", "torch.float16")] == "c2"
    # Triton builds without dtypes in the key keep matching on the prefix alone.
    _Syrk.cache = {(2048, 6144, 1, False): "c2"}
    assert M._half_gram_config(_Kernel, key) == 2


@pytest.mark.parametrize(
    "coefficients, ok",
    [
        (CO, True),
        ((2.0, -1.5, 0.5), False),  # validated for the default coefficients only
        ((1.0, 1.0, 0.0), False),
        ((48.0, -96.0, 49.0), False),  # 48^3 overflows the float16 accumulator
        ((64.0, -63.0, 0.0), False),
        ((torch.tensor(3.4445), -4.7750, 2.0315), False),  # Triton takes `a` as a scalar argument
    ],
)
def test_gram_path_only_for_coefficients_float16_can_hold(monkeypatch, coefficients, ok):
    M = _load()
    kernel = _kernel_module()
    _on_cpu(monkeypatch, M, kernel, _torch_sym_gram)
    X = torch.zeros(16, 40, dtype = torch.bfloat16)
    X[0, 0] = 1
    assert M._gram_gpu_coefficients_ok(coefficients) is ok
    before = M._GRAM_GPU_CALLS["triton"]
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, coefficients, 3, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + int(ok)
    assert torch.isfinite(out).all()
